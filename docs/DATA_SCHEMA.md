# Data schema

This document lists every input file of the pipeline, every column the code reads, and which columns are needed. The files in `sample_data/` follow it exactly. They are fully synthetic (see "The sample data" below). The real corpora use the same file names and columns, plus further columns that the code ignores.

Times are seconds from the start of the recording (CANDOR-style) or from the start of the episode audio (SPoRC-style). A "word" is a letter-and-apostrophe token.

## Folder layout the scripts expect (repository root)

| Path | Content | Written by |
|---|---|---|
| `data/candor/surveys/survey.parquet` | CANDOR-style survey table (below) | you (download) |
| `data/candor/annotations/qualitative_review/review.csv` | call start and end marks | you |
| `data/candor/transcripts/transcript_natural_turn.parquet` | timed turns | you |
| `data/candor/transcripts/*_raw/*.zip` | word-level recognizer output, one JSON per call (glob in `configs/study.yaml`, key `candor.raw_recognizer_glob`; or set `STUDY1_CANDOR_RAW_ZIP`) | you |
| `data/sporc/metadata/{episode_catalog,episode_metrics,host_episode_index,podcast_catalog}.parquet` | SPoRC-style episode tables | you |
| `data/turns_cache_main/<podcast_id>.parquet` | SPoRC-style turn text of one show | `scripts/fetch_sporc_turns.py` |
| `data/private/*.csv` | study keys, set-aside people | the setup stage (random keys; never shared) |
| `data/derived/`, `outputs/` | window tables and results | the pipeline |

## CANDOR-style tables

### `survey.parquet` (one row per person and call)

| Column | Type | Meaning | Needed |
|---|---|---|---|
| `conversation_id` | string | call identifier; joins to every other CANDOR-style table and to the raw archive member name | yes |
| `user_id` | string | person identifier; joins to `transcript_natural_turn.speaker` | yes |
| `date` | string `YYYY-MM-DD` | calendar date of the call for this person | yes |
| other columns (survey answers) | any | not read | no |

### `review.csv` (one row per call, optional rows)

| Column | Type | Meaning | Needed |
|---|---|---|---|
| `conversation_id` | string | call identifier | yes |
| `true_start_sec` | float, seconds | time when the real conversation starts; turns that start before it are dropped. Empty = unknown (the code then applies its own rule for a very long first turn) | column yes, value optional |
| `true_end_sec` | float, seconds | time when the real conversation ends; turns that start at or after it are dropped. Empty = unknown | column yes, value optional |

### `transcript_natural_turn.parquet` (one row per turn)

| Column | Type | Meaning | Needed |
|---|---|---|---|
| `conversation_id` | string | call; joins to `survey` | yes |
| `turn_id` | int | order of the turn within the call (increasing in time) | yes |
| `is_primary` | bool | true for a main turn; false for a short listener reaction (backchannel) inside another person's turn | yes |
| `speaker` | string | `user_id` of the person who speaks | yes |
| `start` | list of float, seconds | start time of each sentence of the turn; the first entry is the turn start | yes |
| `stop` | list of float, seconds | end time of each sentence; the last entry is the turn end | yes |
| `utterance` | string | text of the turn | yes |
| `utterance_type` | list of string | one label per sentence; the code uses only the value `backchannel` | yes |
| `n_words` | list of int | words per sentence | yes |

The first turn of a call is dropped by the code (it can contain time before the partner arrived). Backchannel rows are not part of the person's words.

### Raw recognizer archive (one zip, one JSON file per call)

Member name: `<conversation_id>--<anything>.json` (a folder prefix is allowed). Used only for speech rate (words per minute of speaking time) and for matching the two audio channels to the two speakers.

```json
{"results": {"items": [
  {"type": "pronunciation", "start_time": "12.34", "end_time": "12.61", "channel_label": "ch_0", "alternatives": [{"content": "yeah"}]}
]}}
```

| Field | Type | Meaning | Needed |
|---|---|---|---|
| `items[].type` | string | only `pronunciation` items are used | yes |
| `items[].start_time`, `end_time` | string with seconds | word times | yes |
| `items[].channel_label` | string | audio channel (two per call) | yes |
| `items[].alternatives[0].content` | string | the word | yes |

A call whose channels cannot be matched to the speakers (each channel at least 50 words and 80% from one speaker) gets no speech rate; the other 15 features are still computed.

## SPoRC-style tables

### `episode_catalog.parquet` (one row per episode)

| Column | Type | Meaning | Needed |
|---|---|---|---|
| `episode_id` | string | episode identifier; joins to the other episode tables and to `turns.episode_id` | yes |
| `podcast_id` | string | show identifier; joins to `podcast_catalog` and names the turn file | yes |
| `num_main_speakers` | int | 1 = host alone, 2 = host with one guest | yes |
| `episode_date` | int, milliseconds since 1970-01-01 | publication date; the study window is set in `configs/study.yaml` (`p1`) | yes |
| `language` | string | language code; must start with `en` | yes |
| `ep_title` | string | title; used to remove duplicates, trailers and advertisements | yes |
| `mp3_url` | string | audio address; used to remove duplicates | yes |
| `duration_seconds` | float | episode length; at least 300 | yes |
| `category1` ... `category10` | string | category labels of the show; used to drop scripted shows | yes (may be empty) |

### `episode_metrics.parquet`

| Column | Type | Meaning | Needed |
|---|---|---|---|
| `episode_id` | string | joins to `episode_catalog` | yes |
| `host_word_count` | int | words by the host (at least 1,000 to be eligible) | yes |
| `guest_word_count` | int | words by the guest (at least 300 for a "guest" episode) | yes |

### `host_episode_index.parquet`

| Column | Type | Meaning | Needed |
|---|---|---|---|
| `episode_id` | string | joins to `episode_catalog` | yes |
| `name_normalized` | string | host name as written in the turn table (lower case); the code keeps episodes with exactly one host name | yes |

### `podcast_catalog.parquet`

| Column | Type | Meaning | Needed |
|---|---|---|---|
| `podcast_id` | string | joins to `episode_catalog` | yes |
| `primary_category` | string | category of the show (setting ladder: at least 10 solo and 10 guest hosts per category) | yes |

### `turns/<podcast_id>.parquet` (one row per turn, all episodes of one show)

| Column | Type | Meaning | Needed |
|---|---|---|---|
| `episode_id` | string | joins to `episode_catalog` | yes |
| `turn_count` | int | order of the turn within the episode | yes |
| `turn_text` | string | text of the turn | yes |
| `start_time`, `end_time` | float, seconds | turn times (the code subtracts the first turn's start) | yes |
| `inferred_speaker_name` | string | speaker name; compared in lower case with `name_normalized` to pick the host's turns | yes |

## Private key files (written by the setup stage; the demo writes them for the sample)

| File | Columns | Meaning |
|---|---|---|
| `data/private/candor_key_map.csv` | `kind`, `corpus_id`, `key` | random study key for each person (`person`) and call (`conversation`) |
| `data/private/candor_pilot_set_aside.csv` | `corpus_user_id` | people set aside for the pilot and left out of the main run (empty in the demo) |
| `data/private/key_map.csv` | `kind`, `study_key`, `corpus_id`, `host_name_normalized` | random study keys for SPoRC hosts, shows and episodes |
| `data/private/pilot_exclusion_list.csv` | `show_key` | shows left out of the main cohort (empty in the demo) |

## Window tables (written by `src/build_windows.py`, read by `src/study_exps.py`)

`data/derived/main_candor_windows.parquet`: one row per stretch and window size. Keys: `person`, `conv`, `partner`, `day` (days since the first call in the data); `size` (250, 500 or 1000 words); `k` (index of the stretch in the call), `pos` (k + 1), `minute` (time of the middle word, minutes). Then, for each of the 16 features, the value and its counts (`<feature>`, `<feature>__num`, `<feature>__den`). `main_sporc_windows.parquet` has `host`, `episode`, `etype` (solo, guest), `day`, `week`, `size`, `k`, `pos`, `minute` and the 12 text features.

## Recognizer-output files (Table S8, row 5)

Table S8 compares speech recognizers on filler words (um, uh). Row 5 is a commercial cloud speech recognizer. The package contains no code that calls it. The scoring code reads that recognizer's output from files: one JSON file per audio unit of the pre-test, named `<unit>.json` (`u00` to `u39`), in any folder you give to `src/followup_w15_pretest.py import-words --dir <folder>`:

```json
{"unit": "u00", "words": [{"word": "um", "start": 0.12, "end": 0.40}, {"word": "so", "start": 0.55, "end": 0.71}]}
```

| Field | Type | Meaning |
|---|---|---|
| `unit` | string | the unit name (informational; the file name decides) |
| `words[].word` | string | one recognized word, fillers included (do not remove "um" or "uh") |
| `words[].start`, `words[].end` | float, seconds from the start of the unit audio | `0 <= start <= end`; words are sorted by start time before scoring |

## The sample data

`sample_data/` is made by `scripts/make_sample_data.py` (fixed seed 20260101; the committed files are its output). Text is invented from a built-in vocabulary of common English words and fillers (um, uh, yeah, okay), so it reads as nonsense. No text, identifier, name or value comes from a real corpus. Identifiers are `user_001`..., `conv_0001`..., `show_001`..., `host_001`..., `ep_0001`.... It has 36 CANDOR-style speakers (3 to 6 calls each, each call with a different partner, 92 calls, 14 to 24 minutes each) and 24 SPoRC-style hosts in two categories (120 episodes, 3 weeks per type). Invented habits (how often a speaker says I, we, you, um, uh, yeah) differ by speaker and show up more as a call goes on, so the pipeline finds a person part, a partner part and a build-up. These effects are planted; they say nothing about people.
