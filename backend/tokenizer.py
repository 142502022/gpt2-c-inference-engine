import json
import os
import re

ASSET_DIR = os.path.join(os.path.dirname(__file__), "tokenizer_assets")
VOCAB_PATH = os.path.join(ASSET_DIR, "vocab.json")
MERGES_PATH = os.path.join(ASSET_DIR, "merges.txt")

with open(VOCAB_PATH, "r", encoding="utf-8") as f:
    encoder = json.load(f)

decoder = {v: k for k, v in encoder.items()}

with open(MERGES_PATH, "r", encoding="utf-8") as f:
    merges = f.read().splitlines()[1:]

bpe_ranks = {
    tuple(merge.split()): i
    for i, merge in enumerate(merges)
    if merge.strip()
}


def bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1))
    bs += list(range(ord("¡"), ord("¬") + 1))
    bs += list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0

    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1

    return dict(zip(bs, [chr(c) for c in cs]))


byte_encoder = bytes_to_unicode()
byte_decoder = {v: k for k, v in byte_encoder.items()}
cache = {}


def get_pairs(word):
    pairs = set()
    prev = word[0]
    for char in word[1:]:
        pairs.add((prev, char))
        prev = char
    return pairs


def bpe(token):
    if token in cache:
        return cache[token]

    word = tuple(token)
    if len(word) == 1:
        return token

    pairs = get_pairs(word)

    while True:
        bigram = min(pairs, key=lambda pair: bpe_ranks.get(pair, float("inf")))
        if bigram not in bpe_ranks:
            break

        first, second = bigram
        new_word = []
        i = 0

        while i < len(word):
            try:
                j = word.index(first, i)
                new_word.extend(word[i:j])
                i = j
            except ValueError:
                new_word.extend(word[i:])
                break

            if i < len(word) - 1 and word[i] == first and word[i + 1] == second:
                new_word.append(first + second)
                i += 2
            else:
                new_word.append(word[i])
                i += 1

        word = tuple(new_word)
        if len(word) == 1:
            break
        pairs = get_pairs(word)

    result = " ".join(word)
    cache[token] = result
    return result


token_pattern = re.compile(
    r"'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+"
)


def encode(text, max_len=32):
    tokens = []

    for token in re.findall(token_pattern, text):
        token = "".join(byte_encoder[b] for b in token.encode("utf-8"))
        tokens.extend(encoder[bpe_token] for bpe_token in bpe(token).split(" "))

    return tokens[:max_len]


def decode(tokens):
    text = "".join(decoder[int(token)] for token in tokens)
    byte_array = bytearray(byte_decoder[c] for c in text)
    return byte_array.decode("utf-8", errors="replace")


def decode_token(token_id):
    return decode([token_id])


def encode_debug(text):
    tokens = encode(text)
    print("TEXT:", text)
    print("TOKENS:", tokens)
    print("DECODED:", decode(tokens))
    return tokens
