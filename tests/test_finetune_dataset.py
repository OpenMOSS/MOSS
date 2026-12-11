import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from finetune_moss import SFTDataset  # noqa: E402


class CharTokenizer:
    eos_token_id = 0

    def encode(self, text):
        return [ord(c) for c in text]


def test_sft_dataset_truncates_turns_to_max_seq_len(tmp_path):
    sample = {
        "meta_instruction": "abc",
        "num_turns": 2,
        "chat": {
            "turn_1": {"Human": "hello"},
            "turn_2": {"Human": "world"},
        },
    }
    (tmp_path / "train.jsonl").write_text(json.dumps(sample) + "\n")

    dataset = SFTDataset(str(tmp_path), CharTokenizer(), max_seq_len=10)

    assert len(dataset) == 1
    input_ids, _, _ = dataset[0]
    assert input_ids.tolist() == [ord(c) for c in "abchello"]
