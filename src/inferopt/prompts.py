"""Fixed, original prompts for repeatable performance and quality experiments."""
import hashlib

PERFORMANCE = (
    "A distributed storage service replicates objects across regions. Describe how a client "
    "can distinguish a transient network failure from a permanent server failure. Consider "
    "timeouts, bounded retries, backoff, and observability. ",
    "A small research laboratory measures the power consumption of a computing device. "
    "Explain how to design an experiment that separates idle power from workload power and "
    "reports uncertainty in the observations. ",
    "A city plans to improve public transport while maintaining access for residents. "
    "Compare the advantages of frequent local routes and a limited express service. ",
    "Consider a program that processes a long sequence of requests. Explain the tradeoffs "
    "between caching previous results, recomputation, and bounded memory usage. ",
)
QUALITY = (
    "Water moves through a watershed as precipitation, runoff, and groundwater. Plants "
    "influence this cycle by absorbing moisture and releasing it through transpiration. "
    "The rate of evaporation depends on temperature, humidity, and wind.",
    "A well-designed experiment changes one factor at a time while keeping the other "
    "conditions stable. Repeated measurements help characterize variability. Independent "
    "validation can reveal assumptions that were overlooked during development.",
    "Libraries preserve information and support learning by making books and other "
    "resources accessible. A catalog allows readers to locate material by subject, title, "
    "or author. Digital archives introduce additional challenges in long-term preservation.",
    "A bicycle converts the motion of the pedals into rotation of the rear wheel. "
    "Different gear ratios change the relationship between force and speed. Friction, "
    "air resistance, and the slope of the road affect the energy required for travel.",
)
CALIBRATION = (
    "Explain how a compiler translates a high-level program into machine instructions.",
    "Describe the seasonal changes in a temperate forest and their effects on animals.",
    "Compare two approaches to scheduling tasks in a shared computing system.",
    "Explain why a reliable measurement requires a calibrated instrument.",
    "Describe the role of feedback in a temperature control system.",
    "Explain the relationship between supply, demand, and prices in a simple market.",
)


def exact_ids(tokenizer, batch: int, length: int):
    """Repeat deterministic text rather than pad, so every token participates in attention."""
    import torch
    rows = []
    for i in range(batch):
        ids = tokenizer.encode(PERFORMANCE[i % len(PERFORMANCE)], add_special_tokens=False)
        if not ids:
            raise ValueError("Tokenizer produced an empty prompt")
        rows.append((ids * ((length + len(ids) - 1) // len(ids)))[:length])
    return torch.tensor(rows, dtype=torch.long)


def workload_hash(ids):
    return hashlib.sha256(ids.cpu().numpy().tobytes()).hexdigest()[:16]
