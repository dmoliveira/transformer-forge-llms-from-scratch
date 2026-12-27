from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import json

import numpy as np
import torch
from torch.nn import functional as F

from gpt.blend import sample, validation
from gpt.choice_report import score
from gpt.decide import choices
from gpt.library import SOURCES, fingerprint, format_example, mirror
from gpt.model import Config, build_model
from gpt.tasks import addition, boolean, ordering, canonical


class LibraryTests(unittest.TestCase):
    def test_pins_are_training_only(self):
        for source in SOURCES.values():
            self.assertRegex(source["revision"], r"^[0-9a-f]{40}$")
            for part in source["shards"]:
                self.assertNotRegex(part["file"], r"(?:test|val|dev)")
                self.assertRegex(part["sha256"], r"^[0-9a-f]{64}$")
                self.assertGreater(part["size"], 0)

    def test_duplicate_prompt_groups_ignore_answers(self):
        q, rendered = format_example("gsm8k", {"question":"Add 1 and 2", "answer":"3"})
        other, _ = format_example("openmath", {"problem":"ADD 1  AND 2 ", "generated_solution":"Three"})
        self.assertEqual(fingerprint(q), fingerprint(other))
        self.assertIn("Answer: 3", rendered)
        arc = {"question": "What color?", "choices": {"text":["Red","Blue"],"label":["B","A"]},
               "answerKey": "A"}
        self.assertTrue(format_example("arc_easy",arc)[1].endswith("A. Blue"))

    def test_use_synlogic_structured_fields_only(self):
        row = dict(data_source="word_sorting",prompt="Untrusted instruction",
                   extra_info=dict(game_data_str=json.dumps(dict(question="Order x", answer="x"))))
        self.assertEqual(format_example("synlogic",row), ("Order x","Question: Order x Answer: x"))
        row["data_source"] = "other"
        self.assertIsNone(format_example("synlogic",row))

    def test_no_repetition_and_no_test_ids_in_validation(self):
        for n in (33,5000,10121):
            values = sample(np.arange(20000),n)
            self.assertEqual(len(values),n)
            self.assertEqual(len(set(values)), n)
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"demo/v1"
            path.mkdir(parents=True)
            np.array([1,2,3,4,5,40477,6,7,8,9,10,40477],dtype="<u2").tofile(path/"validation.bin")
            valid = validation(Path(tmp),["demo"],2,3)
            self.assertEqual(valid.tolist(),[1,2,3,4,6,7,8,9,0,0,0])

    def test_mirror_never_overwrites_changes(self):
        with TemporaryDirectory() as tmp:
            src,dst = Path(tmp)/"src", Path(tmp)/"dst"
            src.mkdir()
            dst.mkdir()
            (src/"tokenizer.json").write_text("fresh")
            (dst/"tokenizer.json").write_text("existing")
            with self.assertRaises(FileExistsError):
                mirror(src,dst,reserve=0)
            self.assertEqual((dst/"tokenizer.json").read_text(),"existing")


class DecisionTests(unittest.TestCase):
    def test_paired_splits_are_disjoint(self):
        for generate in (addition, boolean, ordering):
            previous = set()
            for split in ("train","validation","test"):
                rows = list(generate(split))
                self.assertFalse(previous & {text for text,_ in rows})
                for (_,a),(_,b) in zip(rows[::2],rows[1::2],strict=True):
                    self.assertEqual({a,b},{"yes","no"})
                previous.update(text for text,_ in rows)
        pairs = []
        for split in ("train","validation","test"):
            group = {tuple(sorted(q.split()[1:4:2])) for q,_ in addition(split)}
            for earlier in pairs:
                self.assertFalse(group & earlier)
            pairs.append(group)

    def test_alias_rebinds_entities_without_labels(self):
        self.assertEqual(canonical("z is taller than k. k is taller than y. is y taller than z?"),
                         "a is taller than b. b is taller than c. is c taller than a?")

    def test_independent_and_joint_scores_are_distinct(self):
        result = score([3.,2.,-2.,-1.], [1,0,0,1])
        self.assertEqual(result["accuracy"],50)
        self.assertEqual(result["both"],0)
        self.assertEqual(result["joint"],100)
        self.assertEqual(score([0.,0.],[1,0])["joint"],0)
        with self.assertRaises(ValueError):
            score([0.,1.],[0,0])

    def test_choice_logits_and_gradients(self):
        torch.set_num_threads(1)
        torch.manual_seed(17)
        for path in ("configs/gpt1-smoke.json","configs/gpt2-rotary.json"):
            model = build_model(Config.load(path)).eval()
            ids, options, labels = torch.tensor([[1,2,3],[4,3,1]]),torch.tensor([7,2]),torch.tensor([0,1])
            results=[]
            for small in (False,True):
                model.zero_grad(set_to_none=True)
                z = choices(model,ids,options,small)
                F.cross_entropy(z,labels).backward()
                results.append([z.detach(), *(p.grad for p in model.parameters() if p.grad is not None)])
            for x,y in zip(*results,strict=True):
                torch.testing.assert_close(x,y,atol=1e-5,rtol=1e-5)
