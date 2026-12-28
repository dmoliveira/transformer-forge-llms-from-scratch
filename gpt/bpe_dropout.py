"""Seedable BPE-dropout over the existing GPT-1 vocabulary and merge ranks.

Segmentation follows Algorithm 1 of Provilkov et al. The tokenizer's original
normalizer and pre-tokenizer are reused; no new vocabulary is trained.
"""
import hashlib
import json
from collections import Counter
from pathlib import Path

from tokenizers import Tokenizer

from .tokenizer import SHA256


class SeededBPE:
    def __init__(self, path=Path('datasets/tokenizer.json')):
        if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
            raise ValueError('Tokenizer does not match the pinned GPT-1 revision')
        self.tokenizer = Tokenizer.from_file(str(path))
        value = json.loads(path.read_text())
        model = value['model']
        if model.get('type', 'BPE') != 'BPE' or model['end_of_word_suffix'] != '</w>' or model['unk_token'] != '<unk>':
            raise ValueError('Expected the pinned GPT-1 BPE model')
        self.vocab = model['vocab']
        self.ranks = {}
        for rank, raw in enumerate(model['merges']):
            pair = tuple(raw.split(' ')) if isinstance(raw, str) else tuple(raw)
            if len(pair) != 2 or pair in self.ranks:
                raise ValueError('Malformed or duplicate BPE merge')
            self.ranks[pair] = rank
        self.unknown = self.vocab['<unk>']
        self.separator = self.vocab['\n</w>']
        added = value['added_tokens']
        if len(added) != 1 or added[0]['content'] != '<unk>' or not added[0]['special'] or added[0]['normalized']:
            raise ValueError('Unexpected special-token behavior')

    def word(self, text, probability, rng):
        if not 0 <= probability <= 1 or (probability > 0 and rng is None):
            raise ValueError('Use a probability in [0,1] and a seeded generator')
        pieces = list(text)
        if not pieces:
            return []
        pieces[-1] += '</w>'
        pieces = [piece if piece in self.vocab else '<unk>' for piece in pieces]
        while len(pieces) > 1:
            candidates = []
            for i, pair in enumerate(zip(pieces, pieces[1:])):
                rank = self.ranks.get(pair)
                if rank is not None and (probability == 0 or rng.random() >= probability):
                    candidates.append((rank, i))
            if not candidates:
                break
            _, index = min(candidates)
            merged = pieces[index] + pieces[index + 1]
            if merged not in self.vocab:
                raise ValueError('Merge target is absent from the original vocabulary')
            pieces[index:index + 2] = [merged]
        return [self.vocab[piece] for piece in pieces]

    def encode(self, text, probability=0.0, rng=None):
        """Return IDs and aggregate pieces/words, retaining no normalized text."""
        if not isinstance(text, str):
            raise TypeError('Expected text')
        result, words, pieces_per_word = [], Counter(), 0
        chunks = text.split('<unk>')
        for index, chunk in enumerate(chunks):
            if index:
                result.append(self.unknown)
            normalized = self.tokenizer.normalizer.normalize_str(chunk)
            for word, _ in self.tokenizer.pre_tokenizer.pre_tokenize_str(normalized):
                ids = self.word(word, probability, rng)
                result.extend(ids)
                if len(word) > 1 and word.isalpha():
                    words[word] += 1
                    pieces_per_word += len(ids)
        return result, dict(words=words, word_pieces=pieces_per_word,
                            unknowns=sum(token == self.unknown for token in result))
