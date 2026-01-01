class SimpleTokenizer:
    def __init__(self):
        self.word2idx = {"<pad>": 0, "<unk>": 1}
        self.idx2word = {0: "<pad>", 1: "<unk>"}

    def build_vocab(self, texts):
        idx = 2
        for text in texts:
            for word in text.lower().split():
                if word not in self.word2idx:
                    self.word2idx[word] = idx
                    self.idx2word[idx] = word
                    idx += 1

    def encode(self, text, max_len=10):
        tokens = [self.word2idx.get(w, 1) for w in text.lower().split()]
        tokens = tokens[:max_len]
        return tokens + [0] * (max_len - len(tokens))
