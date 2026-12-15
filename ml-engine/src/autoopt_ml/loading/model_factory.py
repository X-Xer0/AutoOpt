import os
import string
import tempfile

from transformers.models.bert.configuration_bert import BertConfig
from transformers.models.bert.modeling_bert import BertForSequenceClassification
from transformers.models.bert.tokenization_bert import BertTokenizer


def _local_char_tokenizer() -> BertTokenizer:
    """Build a tiny offline WordPiece tokenizer (chars + ##chars).

    Deterministic and network-free; used for tests and as a last-resort
    fallback so create_tiny_bert never depends on Hub availability.
    Token ids stay far below the configured 30522-token embedding.
    """
    specials = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
    chars = list(string.printable.strip())
    vocab = specials + chars + [f"##{c}" for c in chars if not c.isspace()]
    fd, path = tempfile.mkstemp(suffix=".txt")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write("\n".join(vocab))
    return BertTokenizer(vocab_file=path, do_lower_case=True)


def create_tiny_bert(
    num_labels: int = 2,
    hidden_size: int = 64,
    num_hidden_layers: int = 2,
    num_attention_heads: int = 2,
    intermediate_size: int = 128,
    vocab_size: int = 30522,
    seed: int | None = None,
) -> tuple[BertForSequenceClassification, BertTokenizer]:
    if seed is not None:
        import torch

        torch.manual_seed(seed)
    id2label = {i: f"LABEL_{i}" for i in range(num_labels)}
    config = BertConfig(  # type: ignore[call-arg]
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=num_attention_heads,
        intermediate_size=intermediate_size,
        num_labels=num_labels,
        id2label=id2label,
        label2id={v: k for k, v in id2label.items()},
        model_type="bert",
    )
    model = BertForSequenceClassification(config)

    offline = os.environ.get("HF_HUB_OFFLINE") == "1" or os.environ.get("TRANSFORMERS_OFFLINE") == "1"
    if offline:
        tokenizer = _local_char_tokenizer()
    else:
        try:
            tokenizer = BertTokenizer.from_pretrained(
                "bert-base-uncased", trust_remote_code=False
            )
        except Exception:  # noqa: BLE001
            tokenizer = _local_char_tokenizer()

    return model, tokenizer
