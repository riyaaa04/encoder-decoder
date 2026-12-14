"""
Data collection and preprocessing for English-to-Hindi Encoder-Decoder Translation.
"""
import re
import unicodedata
import torch
from torch.utils.data import Dataset, DataLoader

SOS_TOKEN = 0
EOS_TOKEN = 1
PAD_TOKEN = 2
UNK_TOKEN = 3

# Curated parallel corpus (English -> Hindi) covering greetings, travel, tech, and daily life
PARALLEL_CORPUS = [
    ("hello how are you", "नमस्ते आप कैसे हैं"),
    ("i am fine thank you", "मैं ठीक हूँ धन्यवाद"),
    ("what is your name", "आपका नाम क्या है"),
    ("my name is alex", "मेरा नाम एलेक्स है"),
    ("where is the train station", "रेलवे स्टेशन कहाँ है"),
    ("i need help please", "मुझे मदद चाहिए कृपया"),
    ("good morning everyone", "सभी को सुप्रभात"),
    ("good night see you tomorrow", "शुभ रात्रि कल मिलते हैं"),
    ("i love learning artificial intelligence", "मुझे आर्टिफिशियल इंटेलिजेंस सीखना पसंद है"),
    ("this model translates text", "यह मॉडल टेक्स्ट का अनुवाद करता है"),
    ("the weather is very nice today", "आज मौसम बहुत अच्छा है"),
    ("can you speak hindi", "क्या आप हिंदी बोल सकते हैं"),
    ("i speak a little hindi", "मैं थोड़ी हिंदी बोलता हूँ"),
    ("how much does this cost", "इसकी कीमत कितनी है"),
    ("the restaurant is open now", "रेस्तरां अभी खुला है"),
    ("i would like some water", "मुझे थोड़ा पानी चाहिए"),
    ("where is the nearest hospital", "सबसे नजदीकी अस्पताल कहाँ है"),
    ("please call a taxi", "कृपया एक टैक्सी बुलाएं"),
    ("we are going to delhi", "हम दिल्ली जा रहे हैं"),
    ("she is reading a book", "वह एक किताब पढ़ रही है"),
    ("he is writing python code", "वह पायथन कोड लिख रहा है"),
    ("they are working on a project", "वे एक प्रोजेक्ट पर काम कर रहे हैं"),
    ("deep learning is very powerful", "डीप लर्निंग बहुत शक्तिशाली है"),
    ("neural networks learn from data", "न्यूरल नेटवर्क डेटा से सीखते हैं"),
    ("thank you very much", "बहुत बहुत धन्यवाद"),
    ("you are welcome", "आपका स्वागत है"),
    ("excuse me where is the exit", "माफ कीजिए बाहर जाने का रास्ता कहाँ है"),
    ("i do not understand", "मुझे समझ नहीं आया"),
    ("could you repeat that please", "क्या आप कृपया वह दोहरा सकते हैं"),
    ("have a great day", "आपका दिन शुभ हो"),
    ("the meeting starts at nine", "मीटिंग नौ बजे शुरू होती है"),
    ("we need more training data", "हमें अधिक ट्रेनिंग डेटा की आवश्यकता है"),
    ("the system is running fast", "सिस्टम तेजी से चल रहा है"),
    ("open the door please", "कृपया दरवाजा खोलें"),
    ("close the window", "खिड़की बंद करें"),
    ("i am hungry", "मुझे भूख लगी है"),
    ("i am thirsty", "मुझे प्यास लगी है"),
    ("where do you live", "आप कहाँ रहते हैं"),
    ("i live in mumbai", "मैं मुंबई में रहता हूँ"),
    ("this is a good idea", "यह एक अच्छा विचार है"),
]


def normalize_text(text: str) -> str:
    """Lowercase English, preserve Devanagari matras (NFC), and strip punctuation."""
    text = unicodedata.normalize("NFC", text.lower().strip())
    text = re.sub(r"[^a-z0-9\u0900-\u097F\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


class Vocabulary:
    """Maps tokens to integer IDs and back."""

    def __init__(self, name: str):
        self.name = name
        self.word2idx = {"<SOS>": SOS_TOKEN, "<EOS>": EOS_TOKEN, "<PAD>": PAD_TOKEN, "<UNK>": UNK_TOKEN}
        self.idx2word = {SOS_TOKEN: "<SOS>", EOS_TOKEN: "<EOS>", PAD_TOKEN: "<PAD>", UNK_TOKEN: "<UNK>"}
        self.n_words = 4

    def add_sentence(self, sentence: str):
        for word in sentence.split(" "):
            if word and word not in self.word2idx:
                self.word2idx[word] = self.n_words
                self.idx2word[self.n_words] = word
                self.n_words += 1

    def encode(self, sentence: str, add_eos: bool = True):
        tokens = [self.word2idx.get(w, UNK_TOKEN) for w in normalize_text(sentence).split(" ") if w]
        if add_eos:
            tokens.append(EOS_TOKEN)
        return tokens

    def decode(self, indices):
        words = []
        for idx in indices:
            if idx == EOS_TOKEN:
                break
            if idx not in (SOS_TOKEN, PAD_TOKEN):
                words.append(self.idx2word.get(idx, "<UNK>"))
        return " ".join(words)


class TranslationDataset(Dataset):
    """PyTorch Dataset for paired source/target sentences."""

    def __init__(self, pairs, src_vocab: Vocabulary, tgt_vocab: Vocabulary):
        self.pairs = [(src_vocab.encode(src), tgt_vocab.encode(tgt)) for src, tgt in pairs]

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        return torch.tensor(self.pairs[idx][0], dtype=torch.long), torch.tensor(self.pairs[idx][1], dtype=torch.long)


def collate_fn(batch):
    """Pad variable-length sequences in a batch."""
    src_seqs, tgt_seqs = zip(*batch)
    src_padded = torch.nn.utils.rnn.pad_sequence(src_seqs, batch_first=True, padding_value=PAD_TOKEN)
    tgt_padded = torch.nn.utils.rnn.pad_sequence(tgt_seqs, batch_first=True, padding_value=PAD_TOKEN)
    return src_padded, tgt_padded


def build_data(batch_size: int = 8):
    """Build vocabularies and DataLoader from the parallel corpus."""
    src_vocab = Vocabulary("en")
    tgt_vocab = Vocabulary("hi")
    cleaned_pairs = [(normalize_text(src), normalize_text(tgt)) for src, tgt in PARALLEL_CORPUS]

    for src, tgt in cleaned_pairs:
        src_vocab.add_sentence(src)
        tgt_vocab.add_sentence(tgt)

    dataset = TranslationDataset(cleaned_pairs, src_vocab, tgt_vocab)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
    return loader, src_vocab, tgt_vocab, cleaned_pairs
