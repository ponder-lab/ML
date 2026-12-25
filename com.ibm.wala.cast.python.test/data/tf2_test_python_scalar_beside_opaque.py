# Test that accumulating Python strings or numbers drawn from a value the analysis can't read is no
# tensor (https://github.com/wala/ML/issues/1564).


def consume_letters(x):
    assert isinstance(x, str)


def consume_total(x):
    assert isinstance(x, int)


def only_letters(word):
    txt = ""
    for ch in word:
        if "a" <= ch <= "z":
            txt += ch
    return txt


def total_length(words):
    total = 0
    for w in words:
        total += len(w)
    return total


line = "a.wav\tab1c"
wp, text = line.strip().split("\t")
consume_letters(only_letters(text))
consume_total(total_length(line.split("\t")))
