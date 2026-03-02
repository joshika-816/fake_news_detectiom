import requests
import pandas as pd
import os
import io
import subprocess

# URLs for public dataset (GeorgeMcIntire 'fake-real-news-dataset')
FAKE_URL = 'https://raw.githubusercontent.com/GeorgeMcIntire/fake-real-news-dataset/master/Fake.csv'
REAL_URL = 'https://raw.githubusercontent.com/GeorgeMcIntire/fake-real-news-dataset/master/True.csv'

WORKDIR = os.path.dirname(__file__)
LOCAL_CSV = os.path.join(WORKDIR, 'fake_news_dataset.csv')
BACKUP_CSV = os.path.join(WORKDIR, 'fake_news_dataset.backup.csv')


def combine_row(r):
    parts = []
    if 'title' in r and pd.notna(r['title']):
        parts.append(str(r['title']))
    if 'text' in r and pd.notna(r['text']):
        parts.append(str(r['text']))
    return '\n'.join(parts).strip()


def generate_synthetic_dataset(n_per_class=100):
    real_examples = [
        'The ministry announced a new program to improve local infrastructure and public services.',
        'Research shows a steady decline in local pollution levels after new regulations.',
        'City council approves budget for schools and community centers.',
        'The university released a study on economic growth and employment trends.',
        'Local hospital expands vaccination drive to cover more neighborhoods.'
    ]
    fake_examples = [
        'Aliens landed in Chennai and met city leaders last night.',
        'Miracle pill discovered that cures all diseases overnight, scientists hide it.',
        'Celebrities secretly run the stock market from a hidden island.',
        'Government plans to install chips in all citizens via vaccines.',
        'Ancient ruins prove humans came from another planet, archaeologists stunned.'
    ]
    reals = []
    fakes = []
    for i in range(n_per_class):
        reals.append({'text': real_examples[i % len(real_examples)] + f' (report {i})', 'label': 'REAL'})
        fakes.append({'text': fake_examples[i % len(fake_examples)] + f' (claim {i})', 'label': 'FAKE'})
    return pd.DataFrame(reals + fakes)


# Try downloading public datasets; if that fails, fall back to synthetic generation
try:
    print('Attempting to download public datasets...')
    resp_fake = requests.get(FAKE_URL, timeout=20)
    resp_real = requests.get(REAL_URL, timeout=20)
    resp_fake.raise_for_status()
    resp_real.raise_for_status()

    fake_df = pd.read_csv(io.StringIO(resp_fake.text))
    real_df = pd.read_csv(io.StringIO(resp_real.text))

    print('Remote dataset downloaded. Preparing data...')
    fake_df['text_combined'] = fake_df.apply(combine_row, axis=1)
    real_df['text_combined'] = real_df.apply(combine_row, axis=1)

    fake_small = fake_df[['text_combined']].rename(columns={'text_combined': 'text'})
    real_small = real_df[['text_combined']].rename(columns={'text_combined': 'text'})

    fake_small['label'] = 'FAKE'
    real_small['label'] = 'REAL'

    remote_combined = pd.concat([fake_small, real_small], ignore_index=True)
    remote_combined.dropna(subset=['text'], inplace=True)
    merged_remote = remote_combined[['text', 'label']]
    source_df = merged_remote
except Exception as e:
    print('Failed to download remote datasets:', str(e))
    print('Falling back to synthetic dataset generation...')
    source_df = generate_synthetic_dataset(n_per_class=200)


# Load existing local dataset if exists
if os.path.exists(LOCAL_CSV):
    print('Loading existing local dataset...')
    local = pd.read_csv(LOCAL_CSV)
else:
    local = pd.DataFrame(columns=['text', 'label'])

# Combine and deduplicate
combined = pd.concat([local[['text', 'label']], source_df[['text', 'label']]], ignore_index=True)
combined.drop_duplicates(subset=['text'], inplace=True)

# Shuffle
combined = combined.sample(frac=1, random_state=42).reset_index(drop=True)

# Backup original
if os.path.exists(LOCAL_CSV):
    print('Backing up original dataset to', BACKUP_CSV)
    os.replace(LOCAL_CSV, BACKUP_CSV)

# Save combined
combined.to_csv(LOCAL_CSV, index=False)
print('Saved merged dataset to', LOCAL_CSV)
print('Total rows in new dataset:', len(combined))

# Run training script
print('Running training script (train_improved.py)...')
subprocess.check_call(['python', os.path.join(WORKDIR, 'train_improved.py')], cwd=WORKDIR)

print('Training completed. Running API tests...')
subprocess.check_call(['python', os.path.join(WORKDIR, 'test_predict.py')], cwd=WORKDIR)

print('Done.')
