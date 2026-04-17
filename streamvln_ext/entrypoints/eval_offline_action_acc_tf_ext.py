import argparse
import json
import os
import re
import sys
import time
import traceback
from collections import OrderedDict
from typing import Dict, List

import torch
import transformers
from PIL import Image
from tqdm import tqdm
from llava import conversation as conversation_lib

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
STREAMVLN_ROOT = os.path.join(PROJECT_ROOT, "streamvln")
for path in (PROJECT_ROOT, STREAMVLN_ROOT):
    if path not in sys.path:
        sys.path.insert(0, path)

from streamvln.dataset.vln_action_dataset import preprocess  # noqa: E402
from streamvln.utils.utils import DEFAULT_IMAGE_TOKEN, IGNORE_INDEX, IMAGE_TOKEN_INDEX  # noqa: E402
from streamvln_ext.entrypoints.common import apply_ext_args, extract_ext_args  # noqa: E402
from streamvln_ext.model import StreamVLNForCausalLMExt  # noqa: E402


class OfflineTeacherForcingActionAccuracyEvaluator:
    def __init__(self, model, tokenizer, args):
        self.model = model
        self.tokenizer = tokenizer
        self.args = args
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.image_processor = model.get_vision_tower().image_processor

        self.idx2actions = {
            0: "STOP",
            1: "↑",
            2: "←",
            3: "→",
        }
        self.actions2idx = OrderedDict(
            {
                "STOP": [0],
                "↑": [1],
                "←": [2],
                "→": [3],
            }
        )

    def parse_actions(self, text: str) -> List[int]:
        regex = re.compile(r"STOP|Stop|stop|↑|←|→")
        matches = regex.findall(text)
        out = []
        for token in matches:
            if token in {"STOP", "Stop", "stop"}:
                out.append(0)
            elif token == "↑":
                out.append(1)
            elif token == "←":
                out.append(2)
            elif token == "→":
                out.append(3)
        return out

    def normalize_actions(self, raw_actions: List[int]) -> List[int]:
        actions = [int(a) for a in raw_actions if isinstance(a, int)]
        if len(actions) > 0 and actions[0] == -1:
            actions = actions[1:]
        actions = [a for a in actions if a in {0, 1, 2, 3}]
        if self.args.append_stop_if_missing and (len(actions) == 0 or actions[-1] != 0):
            actions.append(0)
        return actions

    def actions2text(self, actions: List[int]) -> str:
        return "".join(self.idx2actions[int(a)] for a in actions)

    def load_items(self):
        anno_path = os.path.join(self.args.dataset_root, "annotations.json")
        with open(anno_path, "r", encoding="utf-8") as f:
            annos = json.load(f)

        records = []
        for item in annos:
            instructions = item.get("instructions", item.get("instruction", None))
            if instructions is None:
                continue
            if not isinstance(instructions, list):
                instructions = [instructions]

            actions = self.normalize_actions(item.get("actions", []))
            if len(actions) == 0:
                continue

            for ins_idx, ins in enumerate(instructions):
                records.append(
                    {
                        "id": item.get("id", len(records)),
                        "ins_idx": ins_idx,
                        "instruction": ins,
                        "video": item.get("video", ""),
                        "actions": actions,
                    }
                )

        return records

    def build_prompt(self, instruction: str) -> str:
        return (
            "You are an autonomous navigation assistant. "
            f"Your task is to {instruction}. "
            "Devise an action sequence to follow the instruction using the four actions: "
            "TURN LEFT (←) or TURN RIGHT (→) by 15 degrees, MOVE FORWARD (↑) by 25 centimeters, or STOP. "
            f"{DEFAULT_IMAGE_TOKEN}."
        )

    def build_dummy_geom(self):
        crop_h = self.image_processor.crop_size["height"]
        crop_w = self.image_processor.crop_size["width"]
        depth = torch.zeros((1, 1, crop_h, crop_w), dtype=torch.float32, device=self.device)
        pose = torch.eye(4, dtype=torch.float32, device=self.device).unsqueeze(0).unsqueeze(0)
        intrinsic = torch.eye(4, dtype=torch.float32, device=self.device).unsqueeze(0).unsqueeze(0)
        return depth, pose, intrinsic

    def evaluate(self):
        items = self.load_items()
        if self.args.max_episodes > 0:
            items = items[: self.args.max_episodes]

        os.makedirs(self.args.output_path, exist_ok=True)

        total_compared = 0
        total_correct = 0
        class_total = {0: 0, 1: 0, 2: 0, 3: 0}
        class_correct = {0: 0, 1: 0, 2: 0, 3: 0}
        error_count = 0

        predictions_path = os.path.join(self.args.output_path, "predictions.jsonl")
        start = time.time()

        with open(predictions_path, "w", encoding="utf-8") as fout:
            for item in tqdm(items, desc="offline_action_acc_tf"):
                try:
                    video_dir = os.path.join(self.args.dataset_root, item["video"], "rgb")
                    if not os.path.isdir(video_dir):
                        raise FileNotFoundError(f"Missing rgb directory: {video_dir}")
                    frame_files = sorted(os.listdir(video_dir))
                    if len(frame_files) == 0:
                        raise RuntimeError(f"Empty rgb directory: {video_dir}")

                    first_frame = os.path.join(video_dir, frame_files[0])
                    image = Image.open(first_frame).convert("RGB")
                    image_tensor = self.image_processor.preprocess(images=image, return_tensors="pt")[
                        "pixel_values"
                    ][0]
                    image_tensor = image_tensor.unsqueeze(0).unsqueeze(0).to(self.device)

                    gt_action_text = self.actions2text(item["actions"])
                    conversation = [
                        {"from": "human", "value": self.build_prompt(item["instruction"])},
                        {"from": "gpt", "value": gt_action_text},
                    ]
                    data_dict = preprocess([conversation], self.tokenizer, True)
                    input_ids = data_dict["input_ids"][0].unsqueeze(0).to(self.device)
                    labels = data_dict["labels"][0].unsqueeze(0).to(self.device)
                    attention_mask = input_ids.ne(self.tokenizer.pad_token_id)

                    depth, pose, intrinsic = self.build_dummy_geom()

                    with torch.inference_mode():
                        outputs = self.model(
                            input_ids=input_ids,
                            attention_mask=attention_mask,
                            labels=labels,
                            images=image_tensor.to(torch.bfloat16 if self.device.type == "cuda" else torch.float32),
                            depths=depth.to(torch.bfloat16 if self.device.type == "cuda" else torch.float32),
                            poses=pose.to(torch.bfloat16 if self.device.type == "cuda" else torch.float32),
                            intrinsics=intrinsic.to(torch.bfloat16 if self.device.type == "cuda" else torch.float32),
                            time_ids=[[0]],
                            task_type=[0],
                            return_dict=True,
                        )

                    pred_ids = outputs.logits.argmax(dim=-1)
                    valid_mask = labels[0] != IGNORE_INDEX
                    valid_positions = torch.where(valid_mask)[0].tolist()

                    input_len = input_ids.shape[1]
                    logits_len = pred_ids.shape[1]
                    image_positions = torch.where(input_ids[0] == IMAGE_TOKEN_INDEX)[0].tolist()
                    total_extra = max(logits_len - input_len, 0)
                    extra_per_image = (
                        (total_extra // len(image_positions)) if len(image_positions) > 0 else 0
                    )

                    mapped_positions = []
                    for pos in valid_positions:
                        shift = 0
                        for img_pos in image_positions:
                            if pos > img_pos:
                                shift += extra_per_image
                        mapped_pos = pos + shift
                        if mapped_pos < logits_len:
                            mapped_positions.append((pos, mapped_pos))

                    gt_token_ids = [labels[0][pos].item() for pos, _ in mapped_positions]
                    pred_token_ids = [pred_ids[0][mapped].item() for _, mapped in mapped_positions]

                    gt_text = self.tokenizer.decode(gt_token_ids, skip_special_tokens=False)
                    pred_text = self.tokenizer.decode(pred_token_ids, skip_special_tokens=False)

                    gt_actions = self.parse_actions(gt_text)
                    pred_actions = self.parse_actions(pred_text)

                    compare_len = min(len(gt_actions), len(pred_actions))
                    correct = 0
                    per_class_total = {0: 0, 1: 0, 2: 0, 3: 0}
                    per_class_correct = {0: 0, 1: 0, 2: 0, 3: 0}
                    for gt, pd in zip(gt_actions[:compare_len], pred_actions[:compare_len]):
                        per_class_total[gt] += 1
                        if gt == pd:
                            correct += 1
                            per_class_correct[gt] += 1

                    total_compared += compare_len
                    total_correct += correct
                    for k in [0, 1, 2, 3]:
                        class_total[k] += per_class_total[k]
                        class_correct[k] += per_class_correct[k]

                    rec = {
                        "id": item["id"],
                        "ins_idx": item["ins_idx"],
                        "video": item["video"],
                        "instruction": item["instruction"],
                        "compare_len": compare_len,
                        "correct": correct,
                        "episode_action_acc": (correct / compare_len) if compare_len > 0 else 0.0,
                        "gt_len": len(gt_actions),
                        "pred_len": len(pred_actions),
                    }
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")

                except Exception as exc:
                    error_count += 1
                    rec = {
                        "id": item.get("id", -1),
                        "ins_idx": item.get("ins_idx", 0),
                        "video": item.get("video", ""),
                        "instruction": item.get("instruction", ""),
                        "error": str(exc),
                        "traceback": traceback.format_exc(),
                    }
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")

        elapsed = time.time() - start
        overall_acc = (total_correct / total_compared) if total_compared > 0 else 0.0
        per_class_acc = {
            str(k): (class_correct[k] / class_total[k]) if class_total[k] > 0 else 0.0
            for k in [0, 1, 2, 3]
        }

        summary = {
            "metric": "offline_action_micro_accuracy_min_len_teacher_forcing",
            "dataset_root": self.args.dataset_root,
            "num_episodes_eval": len(items),
            "num_episodes_error": error_count,
            "num_actions_compared": total_compared,
            "num_actions_correct": total_correct,
            "overall_action_acc": overall_acc,
            "per_class_action_acc": per_class_acc,
            "per_class_total": {str(k): v for k, v in class_total.items()},
            "elapsed_seconds": elapsed,
            "model_path": self.args.model_path,
            "token_pruning_flags": os.environ.get("STREAMVLN_EXT_FLAGS", ""),
        }

        with open(os.path.join(self.args.output_path, "summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

        print(json.dumps(summary, ensure_ascii=False, indent=2))


def load_model(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    adapter_config_path = os.path.join(args.model_path, "adapter_config.json")
    if os.path.isfile(adapter_config_path):
        from peft import PeftConfig, PeftModel
        from peft import import_utils as peft_import_utils
        from peft.tuners.lora import model as peft_lora_model

        peft_import_utils.is_bnb_available.cache_clear()
        peft_import_utils.is_bnb_4bit_available.cache_clear()
        peft_import_utils.is_bnb_available = lambda: False
        peft_import_utils.is_bnb_4bit_available = lambda: False
        peft_lora_model.is_bnb_available = lambda: False
        peft_lora_model.is_bnb_4bit_available = lambda: False

        peft_cfg = PeftConfig.from_pretrained(args.model_path)
        base_model_path = args.base_model_path or peft_cfg.base_model_name_or_path

        tokenizer = transformers.AutoTokenizer.from_pretrained(
            base_model_path,
            model_max_length=args.model_max_length,
            padding_side="right",
        )
        if tokenizer.pad_token is None and tokenizer.unk_token is not None:
            tokenizer.pad_token = tokenizer.unk_token
        config = transformers.AutoConfig.from_pretrained(base_model_path)
        base_model = StreamVLNForCausalLMExt.from_pretrained(
            base_model_path,
            attn_implementation="sdpa",
            torch_dtype=dtype,
            config=config,
            low_cpu_mem_usage=False,
        )
        peft_model = PeftModel.from_pretrained(base_model, args.model_path)
        model = peft_model.merge_and_unload()
    else:
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            args.model_path,
            model_max_length=args.model_max_length,
            padding_side="right",
        )
        if tokenizer.pad_token is None and tokenizer.unk_token is not None:
            tokenizer.pad_token = tokenizer.unk_token
        config = transformers.AutoConfig.from_pretrained(args.model_path)
        model = StreamVLNForCausalLMExt.from_pretrained(
            args.model_path,
            attn_implementation="sdpa",
            torch_dtype=dtype,
            config=config,
            low_cpu_mem_usage=False,
        )

    model.model.num_history = args.num_history

    # Ensure preprocess() uses a concrete chat template path instead of falling through to None.
    conversation_lib.default_conversation = conversation_lib.conv_templates["qwen_1_5"]

    model.requires_grad_(False)
    model.to(device)
    model.eval()
    model.reset(1)
    return model, tokenizer


def main():
    ext_args, remaining = extract_ext_args(sys.argv[1:])
    apply_ext_args(ext_args)

    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--base_model_path", type=str, default="")
    parser.add_argument(
        "--dataset_root",
        type=str,
        default="/home/ubuntu/dataset/VLN-Trajectory-Data/R2R/offline_r2r_val_unseen",
    )
    parser.add_argument("--output_path", type=str, required=True)
    parser.add_argument("--num_history", type=int, default=8)
    parser.add_argument("--model_max_length", type=int, default=4096)
    parser.add_argument("--max_episodes", type=int, default=0)
    parser.add_argument(
        "--append_stop_if_missing",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    args = parser.parse_args(remaining)

    model, tokenizer = load_model(args)
    evaluator = OfflineTeacherForcingActionAccuracyEvaluator(model, tokenizer, args)
    evaluator.evaluate()


if __name__ == "__main__":
    main()
