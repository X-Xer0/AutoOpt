#!/bin/sh
set -e

cd /app/apps/api
echo "=== AutoOpt: Running migrations ==="

if echo "$DATABASE_URL" | grep -q "postgresql"; then
    python3 -c "
import os
from sqlalchemy import create_engine, text
db_url = os.environ['DATABASE_URL']
eng = create_engine(db_url)
with eng.connect() as c:
    r = c.execute(text(\"SELECT EXISTS(SELECT 1 FROM information_schema.tables WHERE table_schema='public' AND table_name='alembic_version')\"))
    has_mig = r.scalar()
    if has_mig:
        print('Already migrated.')
    else:
        r2 = c.execute(text(\"SELECT COUNT(*) FROM information_schema.tables WHERE table_schema='public'\"))
        count = r2.scalar()
        if count > 0:
            print('Cleaning leftover tables...')
            c.execute(text('DROP TABLE IF EXISTS artifacts, metrics, optimization_steps, candidate_runs, optimization_jobs, hardware_profiles, datasets, models, logs CASCADE'))
            enums = c.execute(text(\"SELECT typname FROM pg_type WHERE typtype='e'\")).fetchall()
            for e in enums:
                c.execute(text(f'DROP TYPE IF EXISTS \"{e[0]}\" CASCADE'))
            c.commit()
            print('Cleaned.')
    c.commit()
"
fi

alembic upgrade head || alembic stamp head

echo "=== AutoOpt: Seeding demo data ==="
cd /app
python3 -c "
from sqlmodel import Session, select
from autoopt_api.db import engine
from autoopt_api.models.model import Model, Dataset, HardwareProfile, ModelSource, DatasetSource, ModelStatus, DatasetStatus
from autoopt_ml.benchmark.system_probe import probe_system

with Session(engine) as s:
    existing = s.exec(select(Model).limit(1)).first()
    if not existing:
        m = Model(hf_model_id='textattack/bert-base-uncased-SST-2', revision='main', task_type='sequence_classification', architecture='BertForSequenceClassification', label_map={'0': 'negative', '1': 'positive'}, num_parameters=109483778, source=ModelSource.HF_HUB, status=ModelStatus.VALID)
        s.add(m)
        d = Dataset(name='SST-2', source=DatasetSource.HF_HUB, hf_dataset_id='glue', hf_config='sst2', text_column='sentence', label_column='label', label_mapping={'0':0,'1':1}, splits={'train':67349,'validation':872}, max_sequence_length=128, random_seed=42, status=DatasetStatus.VALID)
        s.add(d)
        caps = probe_system()
        hw = HardwareProfile(name='Cloud CPU (auto-detected)', cpu_model=caps.get('cpu_model','unknown'), cpu_cores=caps.get('cpu_cores',8), ram_mb=caps.get('ram_mb',16000), has_gpu=False, is_auto_detected=True)
        s.add(hw)
        s.commit()
        print(f'Seeded: model, dataset, hardware profile')
    else:
        print(f'Already seeded ({len(s.exec(select(Model)).all())} models)')
"

echo "=== AutoOpt: Starting API (port ${PORT:-8000}) ==="
exec uvicorn autoopt_api.main:app --host 0.0.0.0 --port ${PORT:-8000}
