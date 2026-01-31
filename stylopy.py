import math
import re
from collections import Counter
import nltk
import syllapy
import spacy
import wordfreq
import numpy as np
from nltk.sentiment import SentimentIntensityAnalyzer
from nltk.tokenize import RegexpTokenizer, sent_tokenize
from nltk.corpus import stopwords, wordnet
from nltk import FreqDist, pos_tag
from nrclex import NRCLex
from scipy.stats import skew, kurtosis
from textblob import TextBlob


nltk.download("averaged_perceptron_tagger_eng", quiet=True)
nltk.download("vader_lexicon", quiet=True)
nltk.download("stopwords", quiet=True)
nltk.download("punkt_tab", quiet=True)
nltk.download("wordnet", quiet=True)
nltk.download("omw-1.4", quiet=True)
nltk.download("punkt", quiet=True)
nlp = spacy.load("en_core_web_sm")
sia = SentimentIntensityAnalyzer()
print("All packages updated")


class Stylopy:
    def __init__(self, texts, name, ls, color):
        self.name = name
        self.texts = texts
        self.ls = ls
        self.color = color
        self.words = RegexpTokenizer(r"\w+").tokenize(self.texts)
        self.chunked_words = [
            self.words[i : i + 500] for i in range(0, len(self.words), 500)
        ]
        self.calc_word_lengths()
        self.calc_ttr()
        self.calc_syllables()
        self.calc_yule_k()
        self.calc_abstract_noun_count()
        self.calc_most_common_words()
        self.calc_ari()
        self.calc_cli()
        self.calc_smog()
        self.calc_ner()
        self.calc_legomena()
        self.calc_pos_counts()
        self.calc_stop_word_count()
        self.calc_contraction_count()
        self.calc_person_count()
        self.calc_punctuation()
        self.calc_connectives()
        self.calc_complex_sentences()
        self.calc_no_spaces()
        self.calc_emojis()
        self.calc_em_dash()
        self.calc_gunning_fog()
        self.calc_flesch()
        self.calc_paragraphs()
        self.calc_emotion()
        self.calc_capitals()
        self.calc_skew_kurt()
        self.calc_passive()
        self.calc_vader()
        self.calc_herdan()
        self.calc_mtld()
        self.calc_simpson()
        self.calc_syntax_variety()
        self.calc_word_entropy()
        self.calc_syntax_entropy()
        self.calc_topic_drift()
        self.calc_cohesion()
        self.calc_parse_depth()
        self.calc_clauses()
        self.calc_connective_types()
        self.calc_subjectivity()
        self.calc_density()
        self.calc_rare_words()

    def debug(self):
        print(self.texts)

    def calc_word_lengths(self):
        self.word_lengths = [0 for i in range(len(max(self.words, key=len)))]
        self.total_length = 0

        for i, string in enumerate(self.words):
            self.total_length += len(string)

        self.ave_word_length = self.total_length / len(self.words)
        for word in self.words:
            self.word_lengths[len(word) - 1] += 1
        self.word_lengths_x = [i + 1 for i in range(len(self.word_lengths))]

    def calc_ttr(self):
        self.unique_words = len(set(self.words))
        self.ttr = self.unique_words / len(self.words)
        self.chunked_ttr = []
        self.chunked_unique_words = []
        for i in range(len(self.chunked_words)):
            self.chunked_unique_words.append(set(self.chunked_words[i]))
            self.chunked_ttr.append(
                len(self.chunked_unique_words[i]) / len(self.chunked_words[i])
            )
        self.ttr_x = [i + 1 for i in range(len(self.chunked_ttr))]
        self.cttr = self.ttr * (len(self.words) / 2) ** 0.5

    def calc_syllables(self):
        self.syllables = [syllapy.count(word) for word in self.words]
        self.total_syllables = sum(self.syllables)
        self.cum_syllables = [
            sum(self.syllables[: i + 1]) for i in range(len(self.syllables))
        ]
        self.ave_syllables = self.total_syllables / len(self.syllables)
        self.syllables_x = [i + 1 for i in range(len(self.syllables))]

    def calc_yule_k(self):

        self.freq_words = Counter(self.words)

        # f_i = number of word types that occur i times
        self.freq_of_lengths = Counter(self.freq_words.values())
        # Compute the numerator: sum(f_i * i^2)
        self.yule_k_num = sum(freq * (i**2) for i, freq in self.freq_of_lengths.items())

        # Yule's K formula
        self.yule_k = (
            10_000
            * (self.yule_k_num - len(self.freq_words))
            / (len(self.freq_words) ** 2)
        )

        # Yule's I (inverse)
        self.yule_i = (1 / self.yule_k) * 100  # if self.yule_k != 0 else 0
        # print(self.yule_i)
        # print(self.yule_k)

    def is_abstract_noun(self, word):
        self.noun_synonym_sets = wordnet.synsets(word, pos=wordnet.NOUN)
        for synonym_set in self.noun_synonym_sets:
            for category in synonym_set.closure(lambda s: s.hypernyms()):
                if category.name().split(".")[0] in {
                    "attribute",
                    "state",
                    "feeling",
                    "cognition",
                }:
                    return 1
        return 0

    def calc_abstract_noun_count(self):
        self.tagged_words = pos_tag(self.words)
        self.nouns = [word for word, tag in self.tagged_words if tag.startswith("NN")]
        self.abstract_nouns = [0 for n in self.nouns]
        self.abstract_nouns = [self.is_abstract_noun(n.lower()) for n in self.nouns]
        self.cum_abstract_nouns = [
            sum(self.abstract_nouns[: i + 1]) for i in range(len(self.abstract_nouns))
        ]
        self.cum_abstract_nouns_x = [i + 1 for i in range(len(self.cum_abstract_nouns))]

    def calc_most_common_words(self):
        self.stop_words = set(stopwords.words("english"))

        self.filtered_words = [
            word.lower() for word in self.words if word.lower() not in self.stop_words
        ]

        word_count = {}
        for word in self.filtered_words:
            if word in word_count:
                # If the word is already in the dictionary, increment its count
                word_count[word] += 1
            else:
                # If the word is not in the dictionary, add it with a count of 1
                word_count[word] = 1

        # Sort the dictionary by value in descending order of frequency
        self.most_common_dict = sorted(
            word_count.items(), key=lambda x: x[1], reverse=True
        )
        self.most_common_words = [word for word, freq in self.most_common_dict]
        self.most_common_x = [freq for word, freq in self.most_common_dict]

    def calc_ari(self):
        # Tokenize sentences and words
        self.sentences = sent_tokenize(self.texts)

        # Count characters (excluding spaces)
        self.characters = sum(len(word) for word in self.words if word.isalnum())

        # Avoid division by zero
        self.num_sentences = max(len(self.sentences), 1)
        self.num_words = max(len(self.words), 1)
        self.sent_length = self.num_words / self.num_sentences

        # ARI formula
        self.ari = (
            4.71 * (self.characters / self.num_words) + 0.5 * (self.sent_length) - 21.43
        )
        self.ari = round(self.ari, 2)

    def calc_cli(self):

        # Calculate L and S
        L = (sum(len(word) for word in self.words) / len(self.words)) * 100
        S = (len(self.sentences) / len(self.words)) * 100

        # Coleman–Liau Index formula
        self.cli = round((0.0588 * L - 0.296 * S - 15.8), 2)

    def calc_smog(self):
        # Count polysyllabic words (3 or more syllables)
        self.polysyllable_count = sum(1 for s in self.syllables if s >= 3)

        self.smog = (
            1.0430 * math.sqrt(30 * (self.polysyllable_count / len(self.sentences)))
            + 3.1291
        )
        self.smog = round(self.smog, 2)

    def calc_ner(self):
        self.entities = list(nlp(self.texts).ents)
        self.total_entities = len(nlp(self.texts))
        self.person_entities = sum(1 for ent in self.entities if ent.label_ == "PERSON")
        self.date_entities = sum(1 for ent in self.entities if ent.label_ == "DATE")

    def calc_legomena(self):

        fdist = FreqDist()
        self.cum_hapax = []
        self.cum_dis = []

        for i, word in enumerate(self.words, 1):
            fdist[word] += 1
            self.cum_hapax.append(sum(1 for f in fdist.values() if f == 1))
            self.cum_dis.append(sum(1 for f in fdist.values() if f == 2))
        self.cum_hapax_x = [i + 1 for i in range(len(self.cum_hapax))]
        self.cum_dis_x = [i + 1 for i in range(len(self.cum_dis))]

    def calc_pos_counts(self):
        self.tags = [tag for word, tag in pos_tag(self.words)]
        self.grouped_tags = [self.is_grouped_tag(tag) for tag in self.tags]
        counts = dict(
            sorted(Counter(self.grouped_tags).items(), key=lambda item: item[0])
        )
        self.pos_counts_x = counts.keys()
        self.pos_counts = counts.values()

    def is_grouped_tag(self, tag):
        pos_groups = {
            "Verb": ["VB", "VBD", "VBG", "VBN", "VBP", "VBZ"],
            "Noun": ["NN", "NNS", "NNP", "NNPS"],
            "Adjective": ["JJ", "JJR", "JJS"],
            "Adverb": ["RB", "RBR", "RBS"],
            "Pronoun": ["PRP", "PRP$", "WP", "WP$"],
            "Determiner": ["DT", "PDT", "WDT"],
            "Preposition": ["IN", "TO"],
            "Conjunction": ["CC"],
            "Number": ["CD"],
            "Other": [],  # everything else
        }

        for group, tags in pos_groups.items():
            if tag in tags:
                return group
        return "Other"

    def calc_stop_word_count(self):
        counts = Counter(word for word in self.words if word in self.stop_words)
        counts = dict(sorted(counts.items(), key=lambda item: item[0]))
        self.stop_words_count_x = counts.keys()
        self.stop_words_count = counts.values()

    def calc_contraction_count(self):
        text = self.texts.replace("’", "'").lower()
        pattern = r"\b\w+'\w+\b"
        contractions = re.findall(pattern, text)
        countedContractions = dict(Counter(contractions).most_common())
        totalContractions = 0
        # for i in range(len(countedContractions)):
        #    totalContractions += countedContractions[i][1]
        self.contractions_x = countedContractions.keys()
        self.contractions = countedContractions.values()

    def calc_person_count(self):
        self.f_person_count = 0
        self.s_person_count = 0
        self.t_person_count = 0

        # Loop through tokens
        for token in nlp(self.texts):
            if token.pos_ == "PRON":
                # Get morphological features like Person=1, Person=2, etc.
                morph = token.morph.get("Person")
                if morph:
                    person = morph[0]
                    if person == "1":
                        self.f_person_count += 1
                    elif person == "2":
                        self.s_person_count += 1
                    elif person == "3":
                        self.t_person_count += 1

    def calc_punctuation(self):
        self.questions = self.texts.count("?")
        self.exclamations = self.texts.count("!")

        punctuation_chars = {
            ".",
            "?",
            "!",
            ",",
            ":",
            ";",
            "-",
            "–",
            "—",
            "(",
            "[",
            "{",
            "<",
            "'",
            "/",
            "…",
            "*",
            "&",
            "•",
            "#",
            "~",
            "@",
            "^",
            "|",
        }
        self.punctuation = 0
        for char in self.texts:
            if char in punctuation_chars:
                self.punctuation += 1

    def calc_connectives(self):
        connectives = {
            # Contrastive
            "however",
            "although",
            "though",
            "but",
            "yet",
            "whereas",
            "nonetheless",
            "nevertheless",
            "still",
            "on the other hand",
            # Causal
            "because",
            "since",
            "so",
            "therefore",
            "thus",
            "hence",
            "consequently",
            "as a result",
            "and",
            "also",
            "moreover",
            "furthermore",
            "in addition",
            "besides",
            "after",
            "before",
            "while",
            "when",
            "then",
            "meanwhile",
            "subsequently",
            "for example",
            "for instance",
            "that is",
            "namely",
            "in other words",
        }

        # Flatten multi-word connectives (e.g. "in addition") into checks
        found_connectives = []
        text_lower = self.texts.lower()
        for conn in connectives:
            if conn in text_lower:
                found_connectives.append(conn)

        # Count connectives by single words
        self.connective_count = sum(
            1 for word in self.words if word.lower() in connectives
        )

    def calc_complex_sentences(self):
        subordinators = {
            "after",
            "although",
            "as",
            "because",
            "before",
            "even",
            "even if",
            "even though",
            "if",
            "once",
            "since",
            "so that",
            "though",
            "unless",
            "until",
            "when",
            "whenever",
            "where",
            "wherever",
            "while",
        }

        self.complex_count = sum(
            1 for word in self.words if word.lower() in subordinators
        )

        self.complex_sentence_ratio = self.complex_count / max(len(self.sentences), 1)

    def calc_no_spaces(self):
        self.no_spaces = len(self.texts.replace(" ", ""))

    def calc_emojis(self):
        emoji_pattern = re.compile(
            "["
            "\U0001f600-\U0001f64f"
            "\U0001f300-\U0001f5ff"
            "\U0001f680-\U0001f6ff"
            "\U0001f1e0-\U0001f1ff"
            "\U00002700-\U000027bf"
            "\U0001f900-\U0001f9ff"
            "\U00002600-\U000026ff"
            "\U00002b00-\U00002bff"
            "\U0001fa70-\U0001faff"
            "]+",
            flags=re.UNICODE,
        )
        self.emojis = len(emoji_pattern.findall(self.texts))

    def calc_em_dash(self):
        self.em_dash = 0
        for char in self.texts:
            if char == "—":
                self.em_dash += 1

    def calc_gunning_fog(self):
        self.gunning_fog = 0.4 * (
            (self.num_words / self.num_sentences)
            + 100 * (self.polysyllable_count / self.num_words)
        )

    def calc_flesch(self):
        self.flesch = (
            206.835
            - 1.015 * (self.num_words / self.num_sentences)
            - 84.6 * (self.total_syllables / self.num_words)
        )

    def calc_paragraphs(self):
        self.paragraphs = re.split(r"\n\s*\n+", self.texts.strip())
        self.paragraphs = [p.strip() for p in self.paragraphs if p.strip()]
        self.num_paragraphs = len(self.paragraphs)
        if not self.paragraphs:
            self.ave_paragraph = 0
        else:
            self.paragraph_len = [
                len(RegexpTokenizer(r"\w+").tokenize(p)) for p in self.paragraphs
            ]
            self.paragraph_len_x = [i + 1 for i in range(len(self.paragraph_len))]
            self.ave_paragraph = sum(self.paragraph_len) / self.num_paragraphs

    def calc_emotion(self):

        self.plutchik = [
            "anger",
            "anticipation",
            "disgust",
            "fear",
            "joy",
            "sadness",
            "surprise",
            "trust",
        ]
        self.ekman = ["anger", "disgust", "fear", "joy", "sadness", "surprise"]

        # Use NRCLex to extract emotion scores
        self.nrc = NRCLex(self.texts)
        self.raw_emotion = Counter(self.nrc.raw_emotion_scores)
        self.plutchik_count_emotion = [
            self.raw_emotion.get(e, 0) for e in self.plutchik
        ]
        self.plutchik_prop_emotion = [
            e / sum(self.plutchik_count_emotion) for e in self.plutchik_count_emotion
        ]
        self.ekman_count_emotion = [self.raw_emotion.get(e, 0) for e in self.ekman]
        self.ekman_prop_emotion = [
            e / sum(self.ekman_count_emotion) for e in self.ekman_count_emotion
        ]

    def calc_capitals(self):
        self.capitals = len(re.findall(r"\b[A-Z][a-z]+\b", self.texts))

    def calc_skew_kurt(self):
        self.skewness = skew(list(self.freq_words.values()))
        self.kurtosis = kurtosis(list(self.freq_words.values()))

    def calc_passive(self):
        doc = nlp(self.texts)
        self.passive = 0
        for sent in doc.sents:
            has_auxpass = False
            has_nsubjpass = False
            for token in sent:
                if token.dep_ == "auxpass":
                    has_auxpass = True
                if token.dep_ == "nsubjpass":
                    has_nsubjpass = True
            if has_auxpass and has_nsubjpass:
                self.passive += 1

    def calc_vader(self):
        self.sentiment_dict = sia.polarity_scores(self.texts)  # Maybe add other metrics
        self.vader_sentences = [
            sia.polarity_scores(sent)["compound"] for sent in self.sentences
        ]
        self.vader_sentences_x = [i + 1 for i in range(len(self.vader_sentences))]
        self.vader = self.sentiment_dict["compound"]

        self.vader_variance = np.std(self.vader_sentences)

    def calc_herdan(self):
        self.herdan = math.log(self.unique_words) / math.log(self.num_words)

    def calc_mtld(self):
        types = set()
        self.mtld, self.mtld_factors = [], []
        # token_count = 0
        # factor_count = 0
        threshold = 0.72

        for i, token in enumerate(self.words, start=1):
            types.add(token)
            ttr = len(types) / i
            self.mtld.append(ttr)
            if ttr <= threshold:
                # factor_count += 1
                self.mtld_factors.append(i)
                types = set()

    def calc_simpson(self):
        freq_sentences = Counter(self.sentences)
        self.simpson = sum(
            [
                (float(freq) / float(self.num_sentences)) ** 2
                for freq in freq_sentences.values()
            ]
        )

    def calc_syntax_variety(self):
        doc = nlp(self.texts)

        # Get POS tag patterns per sentence
        pos_patterns = []
        for sent in doc.sents:
            pos_seq = " ".join([token.pos_ for token in sent if not token.is_punct])
            if pos_seq:  # skip empty sentences
                pos_patterns.append(pos_seq)

        # Count unique patterns
        pattern_counts = Counter(pos_patterns)

        # Syntax Variety: proportion of unique syntactic patterns
        self.syntax_variety = len(pattern_counts) / len(pos_patterns)

    def calc_word_entropy(self):
        """
        Calculate the Shannon entropy of word distribution in a text.
        Measures unpredictability in word usage.
        """

        # Calculate entropy
        self.word_entropy = -sum(
            (freq / self.num_words) * math.log2(freq / self.num_words)
            for freq in self.freq_words.values()
        )
        self.norm_word_entropy = self.word_entropy / math.log2(len(self.freq_words))

    def calc_syntax_entropy(self):
        doc = nlp(self.texts)
        pos_tags = [token.pos_ for token in doc if not token.is_punct]
        pos_freqs = Counter(pos_tags)
        N_pos = sum(pos_freqs.values())

        self.syntax_entropy = -sum(
            (freq / N_pos) * math.log2(freq / N_pos) for freq in pos_freqs.values()
        )

        self.norm_syntax_entropy = self.syntax_entropy / math.log2(len(pos_freqs))

    def calc_topic_drift(self):
        doc = nlp(self.texts)
        sentences = [sent for sent in doc.sents if len(sent) > 1]

        similarities = []
        for i in range(len(sentences) - 1):
            v1 = sentences[i].vector.reshape(1, -1)
            v2 = sentences[i + 1].vector.reshape(1, -1)
            sim = (
                np.dot(v1.flatten(), v2.flatten())
                / (np.linalg.norm(v1) * np.linalg.norm(v2))
                if np.linalg.norm(v1) and np.linalg.norm(v2)
                else 0.0
            )
            similarities.append(sim)

        self.topic_similarity = float(np.mean(similarities))
        self.topic_drift = 1 - self.topic_similarity

    def calc_cohesion(self):
        doc = nlp(self.texts)
        sentences = [sent for sent in doc.sents if len(sent) > 1]
        if len(sentences) < 2:
            return 0.0

        overlaps = []
        prev_refs = set()

        for sent in sentences:
            # Extract referential tokens (nouns + pronouns)
            refs = {
                token.lemma_.lower()
                for token in sent
                if token.pos_ in {"NOUN", "PRON"} and not token.is_stop
            }

            # Compute overlap with previous sentence
            if prev_refs:
                inter = len(refs & prev_refs)
                denom = len(refs | prev_refs)
                cohesion = inter / denom if denom > 0 else 0
                overlaps.append(cohesion)

            prev_refs = refs

        # Average overlap across sentence pairs
        self.cohesion = sum(overlaps) / len(overlaps)

    def calc_parse_depth(self):
        doc = nlp(self.texts)
        depths = []

        for sent in doc.sents:
            # Compute depth of each token in sentence (distance to root)
            token_depths = [len(list(token.ancestors)) for token in sent]
            if token_depths:
                depths.append(max(token_depths))  # sentence tree depth = longest chain

        self.parse_depth = sum(depths) / len(depths)

    def calc_clauses(self):
        self.total_clauses = len(self.sentences)
        for sent in self.sentences:
            self.total_clauses += 1 + sent.count(",") + sent.count(";")

        self.subordination_ratio = self.complex_count / self.total_clauses

    def calc_connective_types(self):
        doc = nlp(self.texts.lower())
        tokens = [token.text for token in doc]
        connectives = {
            "subordinating": {
                "after", "although", "as", "because", "before", "even if", "even though", "if",
                "once", "since", "so that", "though", "unless", "until", "when", "whenever",
                "where", "wherever", "while"
            },
            "coordinating": {
                "and", "but", "or", "nor", "for", "so", "yet"
            },
            "discourse_markers": {
                "however", "therefore", "moreover", "nevertheless", "furthermore", "meanwhile",
                "thus", "consequently", "nonetheless", "instead", "still", "hence"
            }    
        }
        connective_to_type = {}
        for ctype, words in connectives.items():
            for word in words:
                connective_to_type[word] = ctype

        counts = {"subordinating": 0, "coordinating": 0, "discourse_markers": 0}

        for token in tokens:
            if token in connective_to_type:
                counts[connective_to_type[token]] += 1
        self.connective_types = list(counts.values())
        self.connective_types_x = list(counts.keys())

    def calc_subjectivity(self):
        blob = TextBlob(self.texts)
        self.subjectivity = blob.sentiment.subjectivity

    def calc_density(self):
        doc = nlp(self.texts)
        total_words = 0
        lexical_words = 0
        lexical_pos_tags = {"NOUN", "PROPN", "ADJ", "ADV", "VERB"}

        for token in doc:
            if token.is_alpha:
                total_words += 1
                if token.pos_ in lexical_pos_tags and not token.tag_ in {"MD"}:
                    lexical_words += 1

        self.density = lexical_words / total_words

    def calc_rare_words(self):
        rarity_threshold = 3.5
        rare_words = []

        for word in self.words:
            if word not in self.stop_words:
                freq = wordfreq.zipf_frequency(word, "en")
                if freq < rarity_threshold:
                    rare_words.append(word)
        self.rare = len(rare_words)
        self.unique_rare = len(set(rare_words))