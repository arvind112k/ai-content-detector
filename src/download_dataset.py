import json
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download


def download_hc3_dataset(
    output_path: str | Path = "data/raw/hc3_balanced.csv",
    max_per_class: int = 5000,
    min_chars: int = 80,
    random_state: int = 42,
) -> pd.DataFrame:
    """Download Hello-SimpleAI/HC3 from Hugging Face and build a balanced CSV."""
    jsonl_path = hf_hub_download(
        repo_id="Hello-SimpleAI/HC3",
        filename="all.jsonl",
        repo_type="dataset",
    )

    human_rows: list[dict[str, str]] = []
    ai_rows: list[dict[str, str]] = []

    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            source = str(record.get("source", "hc3"))
            for ans in record.get("human_answers", []) or []:
                text = str(ans).strip()
                if len(text) >= min_chars:
                    human_rows.append({"text": text, "human_or_ai": "human", "source": source})
            for ans in record.get("chatgpt_answers", []) or []:
                text = str(ans).strip()
                if len(text) >= min_chars:
                    ai_rows.append({"text": text, "human_or_ai": "ai", "source": source})

    human_df = pd.DataFrame(human_rows).drop_duplicates(subset=["text"])
    ai_df = pd.DataFrame(ai_rows).drop_duplicates(subset=["text"])

    n_each = min(max_per_class, len(human_df), len(ai_df))
    human_sample = human_df.sample(n=n_each, random_state=random_state)
    ai_sample = ai_df.sample(n=n_each, random_state=random_state)

    combined = (
        pd.concat([human_sample, ai_sample], ignore_index=True)
        .sample(frac=1.0, random_state=random_state)
        .reset_index(drop=True)
    )

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(out, index=False)
    print(
        f"Saved balanced HC3 dataset ({len(combined)} rows: {n_each} human, {n_each} AI) to {out}"
    )
    return combined


if __name__ == "__main__":
    download_hc3_dataset()
