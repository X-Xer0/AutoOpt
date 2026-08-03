from transformers.models.bert.configuration_bert import BertConfig
from transformers.models.bert.modeling_bert import BertForSequenceClassification
from transformers.models.bert.tokenization_bert import BertTokenizer


def create_tiny_bert(
    num_labels: int = 2,
    hidden_size: int = 64,
    num_hidden_layers: int = 2,
    num_attention_heads: int = 2,
    intermediate_size: int = 128,
    vocab_size: int = 30522,
) -> tuple[BertForSequenceClassification, BertTokenizer]:
    config = BertConfig(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=num_attention_heads,
        intermediate_size=intermediate_size,
        num_labels=num_labels,
        id2label={0: "LABEL_0", 1: "LABEL_1"},
        label2id={"LABEL_0": 0, "LABEL_1": 1},
        model_type="bert",
    )
    model = BertForSequenceClassification(config)

    try:
        tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
    except Exception:  # noqa: BLE001
        tokenizer = BertTokenizer.from_pretrained("prajjwal1/bert-tiny")

    return model, tokenizer
