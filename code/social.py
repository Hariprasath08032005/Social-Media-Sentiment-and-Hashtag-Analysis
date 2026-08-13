import social_tests as test

### PHASE 1 ###

import pandas as pd
import nltk
nltk.download('vader_lexicon', quiet=True)
from nltk.sentiment.vader import SentimentIntensityAnalyzer

def parse_label(label):
    n_start =0
    n_end =0
    p_start =0
    p_end =0
    parse = dict()
    for i in range(len(label)):
        if n_start ==0 and label[i] == ":":
            n_start = i+2
        elif n_end ==0 and label[i] == "(":
            n_end = i-1
            p_start = i+1
        elif n_end != 0 and p_end ==0 and label[i] == " " :
            p_end = i

    name = label[n_start:n_end]
    parse["name"] = name
    position = label[p_start:p_end]
    parse["position"] = position
    state = label[p_end+6:-1]
    parse["state"] = state

    return parse 

def get_region_from_state(state_df, state):
    # count = 0
    # for i in state_df.state:
    #     if i == state:
    #         break
    #     count += 1
    # region = state_df.region[count] 
    # return region
    row = state_df[state_df["state"]==state]
    return row.iloc[0]["region"]

end_chars = [ " ", "\n", "#", ".", ",", "?", "!", ":", ";", ")" ]
def find_hashtags(message):
    result = []
    for c in range(len(message)):
        if message[c] == "#":
            i = c+1
            while(i<len(message) and message[i] not in end_chars):
                i += 1
            result.append(message[c:i])
    return result


def find_sentiment(classifier, message):
    score_dict  = classifier.polarity_scores(message)
    score = score_dict["compound"]
    if(score < -0.1):
        return (score,"negative")
    elif score > 0.1:
        return (score,"positive")
    else: 
        return (score,"neutral")
    
def add_columns(data, state_df):
    classifier = SentimentIntensityAnalyzer()
    name = []
    position = []
    states = []
    region = []
    for label in data["label"]:
        label_result = parse_label(label)
        name.append(label_result["name"])
        position.append(label_result["position"])
        state = label_result["state"]
        states.append(state)
        reg = get_region_from_state(state_df,state)
        region.append(reg)

    data["name"] = name
    data["position"] = position
    data["state"] = states
    data["region"] = region

    hashtags = []
    scores = []
    sentiments =[]

    for message in data["text"]:
        hashtags.append(find_hashtags(message))
        (score , category) = find_sentiment(classifier,message)
        scores.append(score)
        sentiments.append(category)
    data["hashtags"] = hashtags
    data["score"] = scores
    data["sentiment"] = sentiments
    
    return

### PHASE 2 ###

def get_sentiment_quantiles(data, col_name, col_value):
    if col_name != "":   
        row = data[data[col_name] == col_value]
    else:
        row = data
        
    result = [row["score"].min()]
    result.extend(list(round(row["score"].quantile([0.25,0.50,0.75]),5)))
    result.append(row["score"].max())
    return result

def get_hashtag_subset(data, col_name, col_value):
    data = data[data[col_name] == col_value]
    all_hashtags = set()
    for hash in data["hashtags"]:
        for tag in hash:
            all_hashtags.add(tag)
    return all_hashtags

def get_hashtag_rates(data):
    d = {}
    for hashtags in data["hashtags"]:
        for tag in hashtags:
            if tag not in d:
                d[tag] = 0
            d[tag] += 1
    return d 

def most_common_hashtags(hashtags, count):
    best_only = {}
    while len(best_only) < count:
        current_best = None
        current_count  = 0
        for k in hashtags:
            if hashtags[k] >current_count and k not in best_only:
                print(k,hashtags[k])
                current_best = k
                current_count = hashtags[k]
        best_only[current_best] = current_count
    return best_only 

def get_hashtag_sentiment(data, hashtag):
    total = 0
    count = 0
    for index,row in data.iterrows():
        hashtags = row['hashtags']
        sent = row['sentiment']
        if hashtag in hashtags:
            count += 1
            if sent == 'positive':
                total += 1
            elif sent == 'negative':
                total -= 1

    return total / count   

### RUN CODE ###

# This code runs the test cases to check your work
if __name__ == "__main__":
    test.test_all()
    test.run()