import matplotlib.pyplot as plt
import stylopy
import texts

# import patke

DETAIL = False

strings = texts.strings

chatgpt = stylopy.Stylopy(strings[0], "ChatGPT", "-", "r")
grok = stylopy.Stylopy(strings[1], "Grok", ":", "b")
gemini = stylopy.Stylopy(strings[2], "Gemini", "--", "g")
models = [chatgpt, grok, gemini]

layout = [
    ["ZA", "ZB", "ZH", "ZI", "ZQ", "ZZ", "AK", "AX"],
    ["ZC", "ZD", "ZJ", "ZK", "ZT", "AA", "AL", "AY"],
    ["ZE", "ZF", "ZL", "ZM", "ZR", "AB", "AM", "AZ"],
    ["ZG", "ZP", "ZN", "ZO", "ZS", "AD", "AP", "BA"],
    ["ZU", "ZV", "ZW", "ZY", "ZX", "AC", "AO", "BB"],
    ["AE", "AF", "AJ", "AI", "AH", "AG", "AN", "BC"],
    ["AQ", "AR", "AS", "AT", "AU", "AV", "AW", "BD"],
    ["BE", "BF", "BG", "BH", "BI", "BJ", "BK", "BL"],
]

HEIGHT = len(layout) * 4
WIDTH = len(layout[0]) * 3


fig, axes = plt.subplot_mosaic(layout, figsize=(WIDTH, HEIGHT))
"""
polar_keys = ["ao", "an"]
for key, ax in axes.items():
    if key in polar_keys:
        # Replace normal axis with a polar one at same position
        pos = ax.get_position()
        ax.remove()
        axes[key] = fig.add_axes(pos, polar=True)
"""

for model in models:
    axes["ZA"].plot(
        model.syllables_x,
        model.cum_syllables,
        ls=model.ls,
        color=model.color,
        label=model.name,
    )
# axes["A"].axhline(y = model.ave_syllables, ls=model.ls, color=model.color, label=model.name)

axes["ZA"].set_title("Syllables", fontsize=16)
axes["ZA"].set_xlabel("Word number", fontsize=12)
axes["ZA"].set_ylabel("Number of syllables", fontsize=12)
axes["ZA"].legend(loc="lower right")

for model in models:
    if DETAIL:
        axes["ZB"].plot(model.ttr_x, model.chunked_ttr, ls=model.ls, color=model.color)
    axes["ZB"].axhline(y=model.ttr, ls=model.ls, color=model.color, label=model.name)

axes["ZB"].set_title("TTR", fontsize=16)
if DETAIL:
    axes["ZB"].set_title("TTR for every 500 words", fontsize=16)
if DETAIL:
    axes["ZB"].set_xlabel("Chunk (500 words)", fontsize=12)
if not DETAIL:
    axes["ZB"].get_xaxis().set_ticks([])
axes["ZB"].set_ylabel("TTR", fontsize=12)
axes["ZB"].legend(loc="upper right")

for model in models:
    axes["ZC"].plot(
        model.word_lengths_x,
        model.word_lengths,
        ls=model.ls,
        color=model.color,
        label=model.name,
    )
    if DETAIL:
        axes["ZC"].axvline(x=model.ave_word_length, ls=model.ls, color=model.color)

axes["ZC"].set_title("Word length frequency", fontsize=16)
axes["ZC"].set_xlabel("Word length", fontsize=12)
axes["ZC"].set_ylabel("Frequency", fontsize=12)
axes["ZC"].legend(loc="upper right")

for model in models:
    axes["ZD"].axhline(y=model.yule_k, ls=model.ls, color=model.color, label=model.name)

axes["ZD"].set_title("Yule's K", fontsize=16)
axes["ZD"].get_xaxis().set_ticks([])
axes["ZD"].set_ylabel("Yule's K", fontsize=12)
axes["ZD"].legend(loc="upper right")

for model in models:
    axes["ZE"].axhline(y=model.yule_i, ls=model.ls, color=model.color, label=model.name)

axes["ZE"].set_title("Yule's I", fontsize=16)
axes["ZE"].get_xaxis().set_ticks([])
axes["ZE"].set_ylabel("Yule's I", fontsize=12)
axes["ZE"].legend(loc="upper right")

for model in models:
    axes["ZF"].plot(
        model.cum_abstract_nouns_x,
        model.cum_abstract_nouns,
        ls=model.ls,
        color=model.color,
        label=model.name,
    )

axes["ZF"].set_title("Abstract Nouns", fontsize=16)
axes["ZF"].set_xlabel("Word number", fontsize=12)
axes["ZF"].set_ylabel("No. of abstract nouns", fontsize=12)
axes["ZF"].legend(loc="lower right")

for model in models:
    axes["ZG"].plot(
        model.most_common_words[:10],
        model.most_common_x[:10],
        ls=model.ls,
        color=model.color,
        label=model.name,
    )
    axes["ZG"].tick_params(axis="x", rotation=90)
axes["ZG"].set_title("Most common words", fontsize=16)
axes["ZG"].set_xlabel("Word", fontsize=12)
axes["ZG"].set_ylabel("Frequency", fontsize=12)
axes["ZG"].legend(loc="upper right")

for model in models:
    axes["ZH"].axhline(y=model.cttr, ls=model.ls, color=model.color, label=model.name)

axes["ZH"].set_title("Corrected TTR", fontsize=16)
axes["ZH"].get_xaxis().set_ticks([])
axes["ZH"].set_ylabel("Corrected TTR", fontsize=12)
axes["ZH"].legend(loc="upper right")

for model in models:
    axes["ZI"].axhline(y=model.ari, ls=model.ls, color=model.color, label=model.name)

axes["ZI"].set_title("Automated Readability Index", fontsize=16)
axes["ZI"].get_xaxis().set_ticks([])
axes["ZI"].set_ylabel("ARI", fontsize=12)
axes["ZI"].legend(loc="upper right")

for model in models:
    axes["ZJ"].axhline(y=model.cli, ls=model.ls, color=model.color, label=model.name)

axes["ZJ"].set_title("Coleman-Liau Index", fontsize=16)
axes["ZJ"].get_xaxis().set_ticks([])
axes["ZJ"].set_ylabel("CLI", fontsize=12)
axes["ZJ"].legend(loc="upper right")

for model in models:
    axes["ZK"].axhline(y=model.smog, ls=model.ls, color=model.color, label=model.name)

axes["ZK"].set_title("SMOG Index", fontsize=16)
axes["ZK"].get_xaxis().set_ticks([])
axes["ZK"].set_ylabel("SMOG", fontsize=12)
axes["ZK"].legend(loc="upper right")

for model in models:
    axes["ZL"].axhline(
        y=model.total_entities, ls=model.ls, color=model.color, label=model.name
    )

axes["ZL"].set_title("Total Entities", fontsize=16)
axes["ZL"].get_xaxis().set_ticks([])
axes["ZL"].set_ylabel("Entities", fontsize=12)
axes["ZL"].legend(loc="upper right")

for model in models:
    axes["ZM"].axhline(
        y=model.person_entities, ls=model.ls, color=model.color, label=model.name
    )

axes["ZM"].set_title("Person Entities", fontsize=16)
axes["ZM"].get_xaxis().set_ticks([])
axes["ZM"].set_ylabel("Entities", fontsize=12)
axes["ZM"].legend(loc="upper right")

for model in models:
    axes["ZN"].axhline(
        y=model.date_entities, ls=model.ls, color=model.color, label=model.name
    )

axes["ZN"].set_title("Date Entities", fontsize=16)
axes["ZN"].get_xaxis().set_ticks([])
axes["ZN"].set_ylabel("Entities", fontsize=12)
axes["ZN"].legend(loc="upper right")

for model in models:
    axes["ZO"].plot(
        model.cum_hapax_x,
        model.cum_hapax,
        ls=model.ls,
        color=model.color,
        label=model.name,
    )
axes["ZO"].set_title("Cumulative hapax legomenon", fontsize=16)
axes["ZO"].set_xlabel("Word", fontsize=12)
axes["ZO"].set_ylabel("Hapax legomenon", fontsize=12)
axes["ZO"].legend(loc="upper right")

for model in models:
    axes["ZP"].plot(
        model.cum_dis_x,
        model.cum_dis,
        ls=model.ls,
        color=model.color,
        label=model.name,
    )
axes["ZP"].set_title("Cumulative dis legomenon", fontsize=16)
axes["ZP"].set_xlabel("Word", fontsize=12)
axes["ZP"].set_ylabel("Dis legomenon", fontsize=12)
axes["ZP"].legend(loc="upper right")

for model in models:
    axes["ZQ"].plot(
        model.pos_counts_x,
        model.pos_counts,
        ls=model.ls,
        color=model.color,
        label=model.name,
    )
    axes["ZQ"].tick_params(axis="x", rotation=90)
axes["ZQ"].set_title("Freq. of word types", fontsize=16)
axes["ZQ"].set_xlabel("Word type", fontsize=12)
axes["ZQ"].set_ylabel("Frequency", fontsize=12)
axes["ZQ"].legend(loc="upper right")

for model in models:
    axes["ZR"].axhline(
        y=model.sent_length, ls=model.ls, color=model.color, label=model.name
    )

axes["ZR"].set_title("Average sentence length", fontsize=16)
axes["ZR"].get_xaxis().set_ticks([])
axes["ZR"].set_ylabel("Sentence length", fontsize=12)
axes["ZR"].legend(loc="upper right")

for model in models:
    axes["ZS"].plot(
        list(model.stop_words_count_x)[:10],
        list(model.stop_words_count)[:10],
        ls=model.ls,
        color=model.color,
        label=model.name,
    )
    axes["ZS"].tick_params(axis="x", rotation=90)
axes["ZS"].set_title("Freq. of stop words", fontsize=16)
axes["ZS"].set_xlabel("Stop word", fontsize=12)
axes["ZS"].set_ylabel("Frequency", fontsize=12)
axes["ZS"].legend(loc="upper right")

for model in models:
    axes["ZT"].plot(
        list(model.contractions_x)[:10],
        list(model.contractions)[:10],
        ls=model.ls,
        color=model.color,
        label=model.name,
    )
    axes["ZT"].tick_params(axis="x", rotation=90)
axes["ZT"].set_title("Freq. of contractions", fontsize=16)
axes["ZT"].set_xlabel("Contraction", fontsize=12)
axes["ZT"].set_ylabel("Frequency", fontsize=12)
axes["ZT"].legend(loc="upper right")

for model in models:
    axes["ZU"].axhline(
        y=model.f_person_count, ls=model.ls, color=model.color, label=model.name
    )

axes["ZU"].set_title("First person references", fontsize=16)
axes["ZU"].get_xaxis().set_ticks([])
axes["ZU"].set_ylabel("References", fontsize=12)
axes["ZU"].legend(loc="upper right")

for model in models:
    axes["ZV"].axhline(
        y=model.s_person_count, ls=model.ls, color=model.color, label=model.name
    )

axes["ZV"].set_title("Second person references", fontsize=16)
axes["ZV"].get_xaxis().set_ticks([])
axes["ZV"].set_ylabel("References", fontsize=12)
axes["ZV"].legend(loc="upper right")

for model in models:
    axes["ZW"].axhline(
        y=model.t_person_count, ls=model.ls, color=model.color, label=model.name
    )

axes["ZW"].set_title("Third person references", fontsize=16)
axes["ZW"].get_xaxis().set_ticks([])
axes["ZW"].set_ylabel("References", fontsize=12)
axes["ZW"].legend(loc="upper right")

for model in models:
    axes["ZX"].axhline(
        y=model.num_words, ls=model.ls, color=model.color, label=model.name
    )

axes["ZX"].set_title("No. of words", fontsize=16)
axes["ZX"].get_xaxis().set_ticks([])
axes["ZX"].set_ylabel("Number", fontsize=12)
axes["ZX"].legend(loc="upper right")

for model in models:
    axes["ZY"].axhline(
        y=model.unique_words, ls=model.ls, color=model.color, label=model.name
    )

axes["ZY"].set_title("No. of unique words", fontsize=16)
axes["ZY"].get_xaxis().set_ticks([])
axes["ZY"].set_ylabel("Number", fontsize=12)
axes["ZY"].legend(loc="upper right")

for model in models:
    axes["ZZ"].axhline(
        y=model.questions, ls=model.ls, color=model.color, label=model.name
    )

axes["ZZ"].set_title("No. of questions", fontsize=16)
axes["ZZ"].get_xaxis().set_ticks([])
axes["ZZ"].set_ylabel("Number", fontsize=12)
axes["ZZ"].legend(loc="upper right")

for model in models:
    axes["AA"].axhline(
        y=model.exclamations, ls=model.ls, color=model.color, label=model.name
    )

axes["AA"].set_title("No. of exclamations", fontsize=16)
axes["AA"].get_xaxis().set_ticks([])
axes["AA"].set_ylabel("Number", fontsize=12)
axes["AA"].legend(loc="upper right")

for model in models:
    axes["AB"].axhline(
        y=model.punctuation, ls=model.ls, color=model.color, label=model.name
    )

axes["AB"].set_title("No. of punctuation marks", fontsize=16)
axes["AB"].get_xaxis().set_ticks([])
axes["AB"].set_ylabel("Number", fontsize=12)
axes["AB"].legend(loc="upper right")

for model in models:
    axes["AC"].axhline(
        y=model.connective_count, ls=model.ls, color=model.color, label=model.name
    )

axes["AC"].set_title("No. of connectives", fontsize=16)
axes["AC"].get_xaxis().set_ticks([])
axes["AC"].set_ylabel("Number", fontsize=12)
axes["AC"].legend(loc="upper right")

for model in models:
    axes["AD"].axhline(
        y=model.complex_count, ls=model.ls, color=model.color, label=model.name
    )

axes["AD"].set_title("No. of complex sentences", fontsize=16)
axes["AD"].get_xaxis().set_ticks([])
axes["AD"].set_ylabel("Number", fontsize=12)
axes["AD"].legend(loc="upper right")

for model in models:
    axes["AE"].axhline(
        y=model.num_sentences, ls=model.ls, color=model.color, label=model.name
    )

axes["AE"].set_title("No. of sentences", fontsize=16)
axes["AE"].get_xaxis().set_ticks([])
axes["AE"].set_ylabel("Number", fontsize=12)
axes["AE"].legend(loc="upper right")

for model in models:
    axes["AF"].axhline(
        y=model.no_spaces, ls=model.ls, color=model.color, label=model.name
    )

axes["AF"].set_title("No. of characters (bar spaces)", fontsize=16)
axes["AF"].get_xaxis().set_ticks([])
axes["AF"].set_ylabel("Number", fontsize=12)
axes["AF"].legend(loc="upper right")

for model in models:
    axes["AG"].axhline(y=model.emojis, ls=model.ls, color=model.color, label=model.name)

axes["AG"].set_title("No. of emojis", fontsize=16)
axes["AG"].get_xaxis().set_ticks([])
axes["AG"].set_ylabel("Number", fontsize=12)
axes["AG"].legend(loc="upper right")

for model in models:
    axes["AH"].axhline(
        y=model.em_dash, ls=model.ls, color=model.color, label=model.name
    )

axes["AH"].set_title("No. of em dashes", fontsize=16)
axes["AH"].get_xaxis().set_ticks([])
axes["AH"].set_ylabel("Number", fontsize=12)
axes["AH"].legend(loc="upper right")

for model in models:
    axes["AI"].axhline(
        y=model.gunning_fog, ls=model.ls, color=model.color, label=model.name
    )

axes["AI"].set_title("Gunning Fog Index", fontsize=16)
axes["AI"].get_xaxis().set_ticks([])
axes["AI"].set_ylabel("Index", fontsize=12)
axes["AI"].legend(loc="upper right")

for model in models:
    axes["AJ"].axhline(y=model.flesch, ls=model.ls, color=model.color, label=model.name)

axes["AJ"].set_title("Flesch Reading Ease", fontsize=16)
axes["AJ"].get_xaxis().set_ticks([])
axes["AJ"].set_ylabel("Score", fontsize=12)
axes["AJ"].legend(loc="upper right")

for model in models:
    axes["AK"].axhline(
        y=model.num_paragraphs, ls=model.ls, color=model.color, label=model.name
    )

axes["AK"].set_title("No. of Paragraphs", fontsize=16)
axes["AK"].get_xaxis().set_ticks([])
axes["AK"].set_ylabel("Number", fontsize=12)
axes["AK"].legend(loc="upper right")

for model in models:
    axes["AL"].axhline(
        y=model.ave_paragraph, ls=model.ls, color=model.color, label=model.name
    )

axes["AL"].set_title("Average Paragraph Length", fontsize=16)
axes["AL"].get_xaxis().set_ticks([])
axes["AL"].set_ylabel("Words", fontsize=12)
axes["AL"].legend(loc="upper right")

for model in models:
    axes["AM"].plot(
        model.paragraph_len_x,
        model.paragraph_len,
        ls=model.ls,
        color=model.color,
        label=model.name,
    )
axes["AM"].set_title("Length of each paragraph", fontsize=16)
axes["AM"].set_xlabel("Stop word", fontsize=12)
axes["AM"].set_ylabel("Frequency", fontsize=12)
axes["AM"].legend(loc="upper right")

for model in models:
    axes["AN"].plot(
        model.ekman,
        model.ekman_prop_emotion,
        ls=model.ls,
        color=model.color,
        label=model.name,
    )
axes["AN"].set_title("Ekman Emotions", fontsize=16)
axes["AN"].set_xlabel("Emotion", fontsize=12)
axes["AN"].set_ylabel("Relative Usage", fontsize=12)
axes["AN"].legend(loc="upper right")

for model in models:
    axes["AO"].plot(
        model.plutchik,
        model.plutchik_prop_emotion,
        ls=model.ls,
        color=model.color,
        label=model.name,
    )
axes["AO"].set_title("Plutchik Emotions", fontsize=16)
axes["AO"].set_xlabel("Emotion", fontsize=12)
axes["AO"].set_ylabel("Relative Usage", fontsize=12)
axes["AO"].legend(loc="upper right")

for model in models:
    axes["AP"].axhline(
        y=model.capitals, ls=model.ls, color=model.color, label=model.name
    )

axes["AP"].set_title("No. of Capitals", fontsize=16)
axes["AP"].get_xaxis().set_ticks([])
axes["AP"].set_ylabel("Number", fontsize=12)
axes["AP"].legend(loc="upper right")

for model in models:
    axes["AQ"].axhline(
        y=model.skewness, ls=model.ls, color=model.color, label=model.name
    )

axes["AQ"].set_title("Word Frequency Skewness", fontsize=16)
axes["AQ"].get_xaxis().set_ticks([])
axes["AQ"].set_ylabel("Skewness", fontsize=12)
axes["AQ"].legend(loc="upper right")

for model in models:
    axes["AR"].axhline(
        y=model.kurtosis, ls=model.ls, color=model.color, label=model.name
    )

axes["AR"].set_title("Word Frequency Kurtosis", fontsize=16)
axes["AR"].get_xaxis().set_ticks([])
axes["AR"].set_ylabel("Kurtosis", fontsize=12)
axes["AR"].legend(loc="upper right")

for model in models:
    axes["AS"].axhline(
        y=model.passive, ls=model.ls, color=model.color, label=model.name
    )

axes["AS"].set_title("Passive Sentences", fontsize=16)
axes["AS"].get_xaxis().set_ticks([])
axes["AS"].set_ylabel("Number", fontsize=12)
axes["AS"].legend(loc="upper right")

for model in models:
    axes["AT"].axhline(y=model.vader, ls=model.ls, color=model.color, label=model.name)

axes["AT"].set_title("Vader Compound Score", fontsize=16)
axes["AT"].get_xaxis().set_ticks([])
axes["AT"].set_ylabel("Score", fontsize=12)
axes["AT"].legend(loc="upper right")

for model in models:
    axes["AU"].axhline(y=model.herdan, ls=model.ls, color=model.color, label=model.name)

axes["AU"].set_title("Herdan's C", fontsize=16)
axes["AU"].get_xaxis().set_ticks([])
axes["AU"].set_ylabel("Score", fontsize=12)
axes["AU"].legend(loc="upper right")

for model in models:
    axes["AV"].plot(
        model.mtld,
        ls=model.ls,
        color=model.color,
        label=model.name,
    )
axes["AV"].set_xlabel("Word number")
axes["AV"].set_ylabel("TTR")
axes["AV"].set_title("MTLD")
axes["AV"].legend()

for model in models:
    axes["AW"].axhline(
        y=model.simpson, ls=model.ls, color=model.color, label=model.name
    )

axes["AW"].set_title("Simpson's D", fontsize=16)
axes["AW"].get_xaxis().set_ticks([])
axes["AW"].set_ylabel("Score", fontsize=12)
axes["AW"].legend(loc="upper right")

for model in models:
    axes["AX"].axhline(
        y=model.syntax_variety, ls=model.ls, color=model.color, label=model.name
    )

axes["AX"].set_title("Syntax Variety", fontsize=16)
axes["AX"].get_xaxis().set_ticks([])
axes["AX"].set_ylabel("Score", fontsize=12)
axes["AX"].legend(loc="upper right")

for model in models:
    axes["AY"].plot(
        model.vader_sentences_x,
        model.vader_sentences,
        ls=model.ls,
        color=model.color,
        label=model.name,
    )
axes["AY"].set_xlabel("Sentence number")
axes["AY"].set_ylabel("Vader Score")
axes["AY"].set_title("Vader by Sentence")
axes["AY"].legend()

for model in models:
    axes["AZ"].axhline(
        y=model.vader_variance, ls=model.ls, color=model.color, label=model.name
    )

axes["AZ"].set_title("Emotion Variance", fontsize=16)
axes["AZ"].get_xaxis().set_ticks([])
axes["AZ"].set_ylabel("Variance", fontsize=12)
axes["AZ"].legend(loc="upper right")

for model in models:
    axes["BA"].axhline(
        y=model.word_entropy, ls=model.ls, color=model.color, label=model.name
    )

axes["BA"].set_title("Word Entropy", fontsize=16)
axes["BA"].get_xaxis().set_ticks([])
axes["BA"].set_ylabel("Entropy", fontsize=12)
axes["BA"].legend(loc="upper right")

for model in models:
    axes["BB"].axhline(
        y=model.norm_word_entropy, ls=model.ls, color=model.color, label=model.name
    )

axes["BB"].set_title("Normalised Word Entropy", fontsize=16)
axes["BB"].get_xaxis().set_ticks([])
axes["BB"].set_ylabel("Entropy", fontsize=12)
axes["BB"].legend(loc="upper right")

for model in models:
    axes["BC"].axhline(
        y=model.syntax_entropy, ls=model.ls, color=model.color, label=model.name
    )

axes["BC"].set_title("Syntax Entropy", fontsize=16)
axes["BC"].get_xaxis().set_ticks([])
axes["BC"].set_ylabel("Entropy", fontsize=12)
axes["BC"].legend(loc="upper right")

for model in models:
    axes["BD"].axhline(
        y=model.norm_syntax_entropy, ls=model.ls, color=model.color, label=model.name
    )

axes["BD"].set_title("Normalised Syntax Entropy", fontsize=16)
axes["BD"].get_xaxis().set_ticks([])
axes["BD"].set_ylabel("Entropy", fontsize=12)
axes["BD"].legend(loc="upper right")

for model in models:
    axes["BE"].axhline(
        y=model.topic_similarity, ls=model.ls, color=model.color, label=model.name
    )

axes["BE"].set_title("Topic Similarity", fontsize=16)
axes["BE"].get_xaxis().set_ticks([])
axes["BE"].set_ylabel("Similarity", fontsize=12)
axes["BE"].legend(loc="upper right")

for model in models:
    axes["BF"].axhline(
        y=model.topic_drift, ls=model.ls, color=model.color, label=model.name
    )

axes["BF"].set_title("Topic Drift", fontsize=16)
axes["BF"].get_xaxis().set_ticks([])
axes["BF"].set_ylabel("Drift", fontsize=12)
axes["BF"].legend(loc="upper right")

for model in models:
    axes["BG"].axhline(
        y=model.cohesion, ls=model.ls, color=model.color, label=model.name
    )

axes["BG"].set_title("Average Cohesion", fontsize=16)
axes["BG"].get_xaxis().set_ticks([])
axes["BG"].set_ylabel("Score", fontsize=12)
axes["BG"].legend(loc="upper right")

for model in models:
    axes["BH"].axhline(
        y=model.parse_depth, ls=model.ls, color=model.color, label=model.name
    )

axes["BH"].set_title("Sentence complexity", fontsize=16)
axes["BH"].get_xaxis().set_ticks([])
axes["BH"].set_ylabel("Score", fontsize=12)
axes["BH"].legend(loc="upper right")

for model in models:
    axes["BI"].axhline(
        y=model.total_clauses, ls=model.ls, color=model.color, label=model.name
    )

axes["BI"].set_title("Total clauses", fontsize=16)
axes["BI"].get_xaxis().set_ticks([])
axes["BI"].set_ylabel("Number", fontsize=12)
axes["BI"].legend(loc="upper right")

for model in models:
    axes["BJ"].axhline(
        y=model.subordination_ratio, ls=model.ls, color=model.color, label=model.name
    )

axes["BJ"].set_title("Subordinate Clause Ratio", fontsize=16)
axes["BJ"].get_xaxis().set_ticks([])
axes["BJ"].set_ylabel("Score", fontsize=12)
axes["BJ"].legend(loc="upper right")

for model in models:
    axes["BK"].plot(
        model.connective_types_x,
        model.connective_types,
        ls=model.ls,
        color=model.color,
        label=model.name,
    )
    axes["BK"].tick_params(axis="x", rotation=90)
axes["BK"].set_title("Connective Type Freq.", fontsize=16)
axes["BK"].set_xlabel("Connective Type", fontsize=12)
axes["BK"].set_ylabel("Frequency", fontsize=12)
axes["BK"].legend(loc="upper right")

for model in models:
    axes["BL"].axhline(
        y=model.subjectivity, ls=model.ls, color=model.color, label=model.name
    )

axes["BL"].set_title("Subjectivity", fontsize=16)
axes["BL"].get_xaxis().set_ticks([])
axes["BL"].set_ylabel("Score", fontsize=12)
axes["BL"].legend(loc="upper right")

print(chatgpt.density)
print(chatgpt.rare)
print(chatgpt.unique_rare)

fig.tight_layout()
fig.savefig("graph.png", dpi=750)
print("Graph saved as 'graph.png'")
