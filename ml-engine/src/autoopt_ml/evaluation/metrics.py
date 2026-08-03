"""Evaluation metrics using Hugging Face Evaluate"""



def compute_accuracy(predictions: list[int], references: list[int]) -> float:
    correct = sum(p == r for p, r in zip(predictions, references))
    return correct / len(references) if references else 0.0


def compute_f1(
    predictions: list[int],
    references: list[int],
    average: str = "macro",
) -> float:
    labels = sorted(set(references) | set(predictions))
    if len(labels) < 2:
        return compute_accuracy(predictions, references)

    f1_scores = []
    for label in labels:
        tp = sum(1 for p, r in zip(predictions, references) if p == label and r == label)
        fp = sum(1 for p, r in zip(predictions, references) if p == label and r != label)
        fn = sum(1 for p, r in zip(predictions, references) if p != label and r == label)

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

        if (precision + recall) > 0:
            f1_scores.append(2 * precision * recall / (precision + recall))
        else:
            f1_scores.append(0.0)

    if average == "macro":
        return sum(f1_scores) / len(f1_scores)
    elif average == "micro":
        total_tp = sum(
            1 for p, r in zip(predictions, references) if p == r
        )
        return total_tp / len(references) if references else 0.0

    return 0.0
