"""Seed demo data - registers demo model and dataset for the guided demo."""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))


def main():
    print("Seeding demo data for AutoOpt...")

    from sqlmodel import Session, select, text
    from autoopt_api.db import engine, init_db
    from autoopt_api.models.model import Model, Dataset, HardwareProfile
    from autoopt_api.models.model import ModelStatus, DatasetStatus, ModelSource, DatasetSource

    init_db()

    with Session(engine) as session:
        existing = session.exec(
            select(Model).limit(1)
        ).first()
        if existing and existing > 0:
            print("Models already seeded. Skipping.")
            return

        model = Model(
            hf_model_id="textattack/bert-base-uncased-SST-2",
            revision="main",
            task_type="sequence_classification",
            architecture="BertForSequenceClassification",
            label_map={"0": "negative", "1": "positive"},
            num_parameters=109_483_778,
            source=ModelSource.HF_HUB,
            status=ModelStatus.VALID,
        )
        session.add(model)

        dataset = Dataset(
            name="SST-2",
            source=DatasetSource.HF_HUB,
            hf_dataset_id="glue",
            hf_config="sst2",
            text_column="sentence",
            text_pair_column=None,
            label_column="label",
            label_mapping={"0": 0, "1": 1},
            splits={"train": 67349, "validation": 872},
            max_sequence_length=128,
            random_seed=42,
            status=DatasetStatus.VALID,
        )
        session.add(dataset)

        import platform, psutil
        hw = HardwareProfile(
            name="Local CPU (auto-detected)",
            cpu_model=platform.processor() or "unknown",
            cpu_cores=psutil.cpu_count(logical=True) or 4,
            ram_mb=psutil.virtual_memory().total // (1024 * 1024),
            has_gpu=False,
            gpu_model=None,
            vram_mb=None,
            is_auto_detected=True,
        )
        session.add(hw)

        session.commit()

        print(f"  Model: {model.hf_model_id} (id={model.id[:8]}...)")
        print(f"  Dataset: {dataset.name} (id={dataset.id[:8]}...)")
        print(f"  Hardware: {hw.name} (id={hw.id[:8]}...)")
        print("Demo data seeded successfully!")


if __name__ == "__main__":
    main()
