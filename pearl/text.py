"""Answer normalisation shared by data building, the reward and evaluation."""
import re

OPEN_HINT = 'Answer the question using a single word or phrase.'
YESNO_HINT = 'Answer yes or no.'

NUM = {w: str(i) for i, w in enumerate('zero one two three four five six seven eight nine ten'.split())}

# DynSuperCLEVR answers use Super-CLEVR's short shape names ("the red school"); the full names are the same object.
# Keys are spaceless; broader categories (car, airplane, bus, bicycle) are deliberately NOT aliases.
SHAPE_ALIASES = {
    'schoolbus': 'school', 'doublebus': 'double', 'doubledecker': 'double', 'doubledeckerbus': 'double',
    'articulatedbus': 'articulated', 'mountainbike': 'mountain', 'mountainbicycle': 'mountain',
    'utilitybike': 'utility', 'utilitybicycle': 'utility', 'tandembike': 'tandem', 'tandembicycle': 'tandem',
    # names used in the official choice list of the DynSuperCLEVR paper (Fig. 10)
    'choppermotorcycle': 'chopper', 'fighteraircraft': 'fighter',
}


def norm_text(s):
    """Open answers: lower-case, drop punctuation/articles/spaces/hyphens, number words -> digits, shape aliases."""
    s = re.sub(r'[^\w\s]', ' ', s.lower())
    words = [NUM.get(w, w) for w in s.split() if w not in ('a', 'an', 'the')]
    s = ''.join(words)
    return SHAPE_ALIASES.get(s, s)


def norm_answer(a):
    a = str(a).strip().lower()
    return {'true': 'yes', 'false': 'no', 'correct': 'yes', 'wrong': 'no'}.get(a, a)


def kind_of(answer):
    return 'yesno' if answer in ('yes', 'no') else 'open'


def hint_for(answer):
    return YESNO_HINT if kind_of(answer) == 'yesno' else OPEN_HINT
