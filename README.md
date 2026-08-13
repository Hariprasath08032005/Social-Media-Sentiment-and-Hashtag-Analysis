# Social Media Sentiment and Hashtag Analysis Using Python

## Overview

This project analyzes social media posts by extracting useful information from text and performing sentiment analysis using Python. It processes post metadata, identifies hashtags, determines sentiment using the VADER sentiment analyzer from NLTK, and provides statistical insights into sentiment distribution and hashtag usage.

## Features

- Parse user labels to extract:
  - Name
  - Position
  - State
- Map each state to its corresponding region.
- Extract hashtags from social media posts.
- Perform sentiment analysis using the VADER Sentiment Analyzer.
- Classify sentiment as:
  - Positive
  - Neutral
  - Negative
- Calculate sentiment score statistics:
  - Minimum
  - 25th percentile
  - Median
  - 75th percentile
  - Maximum
- Analyze hashtag frequency.
- Identify the most common hashtags.
- Calculate the average sentiment associated with each hashtag.

## Technologies Used

- Python 3
- Pandas
- NLTK
- VADER Sentiment Analyzer

## Project Structure

```
.
├── main.py
├── social_tests.py
├── data/
│   ├── social_media.csv
│   └── states.csv
└── README.md
```

## Functions

### Phase 1

- `parse_label()`
  - Extracts name, position, and state from a label.

- `get_region_from_state()`
  - Returns the region corresponding to a state.

- `find_hashtags()`
  - Extracts all hashtags from a social media message.

- `find_sentiment()`
  - Computes the sentiment score and category using VADER.

- `add_columns()`
  - Adds parsed information, hashtags, sentiment scores, and sentiment labels to the dataset.

### Phase 2

- `get_sentiment_quantiles()`
  - Computes sentiment score quantiles.

- `get_hashtag_subset()`
  - Returns unique hashtags for a specified subset of data.

- `get_hashtag_rates()`
  - Counts occurrences of each hashtag.

- `most_common_hashtags()`
  - Returns the most frequently used hashtags.

- `get_hashtag_sentiment()`
  - Computes the average sentiment score for a given hashtag.

## Installation

1. Clone the repository:

```bash
git clone https://github.com/your-username/social-media-sentiment-analysis.git
```

2. Navigate to the project folder:

```bash
cd social-media-sentiment-analysis
```

3. Install the required packages:

```bash
pip install pandas nltk
```

## Running the Project

Execute the Python file:

```bash
python main.py
```

The program will automatically download the required VADER lexicon (if not already installed) and execute the provided test cases.

## Example Output

- Parsed user information
- Sentiment scores and labels
- Extracted hashtags
- Sentiment quantiles
- Most common hashtags
- Hashtag sentiment analysis

## Learning Outcomes

This project demonstrates:

- Data preprocessing with Pandas
- String parsing techniques
- Text mining
- Sentiment analysis using NLP
- Dictionary and list manipulation
- Statistical analysis of datasets
- Python function design and modular programming

## License

This project is intended for educational purposes.
