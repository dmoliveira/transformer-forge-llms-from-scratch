import random
import tempfile
import unittest
from pathlib import Path

from gpt.bpe_dropout import SeededBPE


class SeededBpeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bpe = SeededBPE(Path('datasets/tokenizer.json'))

    def test_zero_probability_matches_original_tokenizer(self):
        for text in ['Hello, WORLD!', 'Once upon a time there was a little girl.',
                     'naïve café — 東京 😀', '<unk> foo<unk>bar <UNK>', 'aaaa banana',
                     '\tSome\nthing\n', 'Hello,   cats!']:
            with self.subTest(text=text):
                actual, _ = self.bpe.encode(text)
                self.assertEqual(actual, self.bpe.tokenizer.encode(text, add_special_tokens=False).ids)

    def test_seeded_dropout_is_reproducible_and_changes_segmentation(self):
        text = 'uncharacteristically extraordinary tokenization '+('beautifully unlikely ' * 8)
        a, _ = self.bpe.encode(text, .1, random.Random(73))
        b, _ = self.bpe.encode(text, .1, random.Random(73))
        c, _ = self.bpe.encode(text, .1, random.Random(137))
        control, _ = self.bpe.encode(text)
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)
        self.assertNotEqual(a, control)
        self.assertTrue(all(0 <= value < len(self.bpe.vocab) for value in a))

    def test_rejects_unpinned_tokenizer_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'tokenizer.json'
            path.write_text('{}')
            with self.assertRaisesRegex(ValueError, 'pinned'):
                SeededBPE(path)

    def test_probability_extremes_and_input_validation(self):
        word = 'uncharacteristically'
        control = self.bpe.word(word, 0, None)
        chars = self.bpe.word(word, 1, random.Random(1))
        self.assertEqual(len(chars), len(word))
        self.assertGreaterEqual(len(chars), len(control))
        with self.assertRaises(ValueError): self.bpe.word(word, -.1, None)
        with self.assertRaises(ValueError): self.bpe.word(word, .1, None)


if __name__ == '__main__': unittest.main()
