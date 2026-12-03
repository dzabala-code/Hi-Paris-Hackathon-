"""Word lists and patterns used by the lexicon method.

Everything here was chosen by reading speeches: the stop lists remove words that the NRC lexicon
scores but that carry no emotion in parliament ("have", "gentleman", "amendement", "été"...), and
the stance patterns catch how a speaker takes a position (thank, support / reject, denounce).
"""
import re

EN_STOP = set("""
a an the and or nor so of to in on at by for with from as into onto about above below than then that this these those
it its it's he him his she her hers they them their theirs we us our ours you your yours i me my mine myself ourselves
be is are was were been being am have has had having do does did doing done will would shall should can could may might
must ought there here now today yesterday tomorrow also just only even still yet again once ever already soon
more most less least other others such own same new one two three four five first second last next each every all any
some both either neither many much few several what which who whom whose when where why how whether if because while
since until unless up down out off over under through during before after between against among within without
mr mrs ms madam sir speaker president chairman chair chairwoman gentleman gentlemen gentlewoman lady ladies friend friends
member members senator senators colleague colleagues hon honourable honorable right learned distinguished noble
house government minister ministers secretary state bill bills amendment amendments clause clauses committee motion
senate congress parliament chamber assembly act section order yield yields yielded time minute minutes said say says
""".split())

FR_STOP = set("""
le la les l' un une des du de d' et ou donc or car que qu' qui quoi dont où ce cet cette ces c' ça cela ceci celui celle
ceux celles il elle ils elles on nous vous je j' tu me m' te t' se s' lui leur leurs y en mon ma mes ton ta tes son sa ses
notre nos votre vos être est sont été était étaient sera seront serait seraient soit soient suis es sommes êtes fut avoir
a ai as avons avez ont avait avaient aura auront aurait auraient eu faire fait faits faites font fera ferait pouvoir peut
peuvent pourrait pourraient pourra pourront pouvons pouvez puisse falloir faut faudrait faudra devoir doit doivent devrait
devons devez aller va vont allons allez dire dit dites par pour sur sous dans avec entre vers chez à au aux comme aussi
bien ainsi alors puis encore déjà toujours ici là tout tous toute toutes autre autres même mêmes chaque plusieurs quelque
quelques certains certaines premier première deux trois point fois an ans année années jour jours
monsieur madame messieurs mesdames mme m président présidente ministre ministres rapporteur rapporteure collègue collègues
sénateur sénatrice sénateurs député députée députés secrétaire état gouvernement commission commissions article articles
amendement amendements sous-amendement alinéa alinéas texte textes projet loi lois avis présent présente scrutin séance
assemblée sénat parole groupe groupes proposition
""".split())

# negation words: flip the valence of the next words
NEGATORS = {"en": {"not", "no", "never", "n't", "nor", "neither", "without", "nobody", "nothing", "none",
                   "cannot", "hardly", "scarcely"},
            "fr": {"pas", "jamais", "rien", "aucun", "aucune", "ni", "sans", "guère", "nullement"}}

# French "ne ... pas" around a word
FR_NE = {"ne", "n'"}
FR_NE_CLOSERS = {"pas", "jamais", "plus", "rien", "guère"}

INTENSIFIERS = {"en": {"very", "extremely", "really", "deeply", "totally", "absolutely", "highly", "so", "utterly",
                       "entirely", "truly", "incredibly", "completely", "particularly", "too", "most"},
                "fr": {"très", "vraiment", "extrêmement", "profondément", "absolument", "totalement", "tellement",
                       "si", "particulièrement", "parfaitement", "complètement", "trop", "fort"}}

DOWNTONERS = {"en": {"slightly", "somewhat", "rather", "fairly", "little", "barely", "partly"},
              "fr": {"peu", "plutôt", "légèrement", "partiellement"}}

CONTRAST = {"en": {"but", "however", "yet", "although", "though"},
            "fr": {"mais", "cependant", "pourtant", "toutefois", "néanmoins"}}

SECOND_PERSON = {"en": {"you", "your", "yours", "yourself"}, "fr": {"vous", "votre", "vos", "vôtre", "vôtres"}}

LANG = {"assemblee": "fr", "senat": "fr", "uk_commons": "en", "us_congress": "en"}

# removed before scoring: speaker headers (US), stage directions, forms of address
SPEAKER_HEADER = re.compile(
    r"^\s*(?:(?:Mr|Mrs|Ms|Miss|Dr|Madam)\.?\s+[A-Z][A-Za-z'\-]*[A-Z][A-Za-z'\-]*(?:\s+[A-Z][A-Za-z'\-]+)*"
    r"(?:\s+of\s+[A-Z][\w ]+?)?|The\s+[A-Z][A-Z ]+(?:\s+pro\s+tempore)?(?:\s*\([^)]*\))?)\.\s")

STAGE = re.compile(r"\((?:[^()]{0,200})\)|\[(?:[^\[\]]{0,200})\]")   # stage directions, references

ADDRESS = re.compile(
    r"\b(?:my\s+)?(?:right\s+)?hon(?:\.|ourable|orable)?\s+(?:and\s+(?:learned|gallant)\s+)?"
    r"(?:friend|gentleman|lady|member|members)s?\b|\bthe\s+(?:distinguished\s+)?(?:gentleman|gentlewoman|senator)"
    r"\s+from\s+(?-i:[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)|\b(?:monsieur|madame)\s+(?:le|la)\s+(?:président|présidente|ministre|"
    r"rapporteur|rapporteure|secrétaire d'état|sénateur|sénatrice)\b|\bmes\s+chers\s+collègues\b", re.IGNORECASE)

PROCEDURAL = re.compile("|".join([
    r"\bamendement n[°o]", r"la parole est à", r"je mets aux voix", r"scrutin public", r"je suis saisie? ",
    r"\bavis (?:de la commission|du gouvernement)\b", r"^\s*(?:dé)?favorable\b", r"^\s*sagesse\b",
    r"\best (?:adopté|retiré|rejeté)e?\b", r"\bsont adoptés\b", r"\b(?:dé)?favorable (?:à|sur) (?:l'|cet|ces)",
    r"\bséance est (?:suspendue|reprise|levée)\b", r"\bvoici le résultat du scrutin\b",
    r"\bunanimous consent\b", r"\bI yield\b", r"\bbalance of my time\b", r"\babsence of a quorum\b",
    r"\bquorum call\b", r"\byeas and nays\b", r"^\s*To ask the\b", r"\bI beg to move\b", r"\brollcall\b",
    r"\bthe Clerk will\b", r"\bwithout objection\b", r"\bI move (?:that|to)\b", r"\bI reserve\b",
    r"\brecorded vote\b", r"\bsend (?:an|the) amendment to the desk\b", r"\bimmediate consideration\b",
]), re.IGNORECASE | re.MULTILINE)

SENTENCE_RE = re.compile(r"(?<=[.!?…;])\s+|\n+")

# stance: in parliament valence is a position, not a topic. "I welcome the funding for
# counter-terrorism" is positive. fixed=True means the pattern already holds its negation.
STANCE = {
    "en": [(+1, False, r"\b(?:I|we) (?:fully |entirely |strongly |very much |certainly |warmly |wholeheartedly )?"
                       r"(?:agree|welcome|support|commend|congratulate|thank|applaud|endorse|praise|appreciate)\b"),
           (+1, False, r"\b(?:thank you|well done|congratulations|hear, hear)\b"),
           (+1, False, r"\b(?:delighted|pleased|glad|grateful|proud|happy|excellent|wonderful|splendid|helpful|"
                       r"constructive|valuable|good point|real difference|success(?:ful)?|achievement)\b"),
           (-1, False, r"\b(?:I|we) (?:strongly |completely |entirely |utterly )?(?:disagree|oppose|object to|regret|"
                       r"deplore|condemn|reject|deny)\b"),
           (-1, False, r"\b(?:wrong|unacceptable|disgrace(?:ful)?|shame(?:ful)?|scandal(?:ous)?|outrage(?:ous)?|"
                       r"appalling|absurd|ridiculous|nonsense|deplorable|disgusting|incompetent|mislead(?:ing)?|"
                       r"lies|lying|unfair|failed|failure|failing|inaccurate|irresponsible|hypocri(?:sy|tical)|"
                       r"pathetic|shambles|chaos|crackers|time warp|overheated|embarrass(?:ed|ing)|blame)\b"),
           (-1, True, r"\b(?:far too|not good enough|not acceptable|not the case|not being fair|no answer|"
                      r"did not (?:endeavor|bother) to answer)\b")],
    "fr": [(+1, False, r"\bje (?:vous |te |les |le |la )?remercie\b|\bmerci\b|\bje (?:me )?(?:félicite|réjouis)\b|"
                       r"\bje (?:tiens à )?salue[rs]?\b|\b(?:je|nous) (?:partage|partageons|soutiens|soutenons|"
                       r"approuve|approuvons)\b|(?<!pas )\bd'accord\b"),
           (+1, False, r"\b(?:excellente?s?|remarquables?|bravo|très bien|bonne nouvelle|satisfaction|satisfaite?s?|"
                       r"heureu(?:x|se)s?|ravie?s?|fière?s?|fiers|réussite|succès|cohérente?s?|équilibrée?s?|"
                       r"constructi(?:f|ve)s?|bonnes? mains|panache|améliorons|progrès)\b"),
           (-1, False, r"\b(?:je|nous) (?:regrette|regrettons|dénonce|dénonçons|condamne|condamnons|conteste|"
                       r"contestons|refuse|refusons|déplore|déplorons)\b|\bm'oppose\b|\bnous opposons\b|\bdésaccord\b"),
           (-1, False, r"\b(?:fau(?:x|sse)|inacceptables?|insupportables?|inadmissibles?|intolérables?|scandales?|"
                       r"scandaleu(?:x|ses?)|hontes?|honteu(?:x|ses?)|absurdes?|ridicules?|lamentables?|déplorables?|"
                       r"choquante?s?|mensonges?|hypocrisies?|hypocrites?|incohérente?s?|incompétente?s?|injustes?|"
                       r"inutiles?|erreurs?|échecs?|défaillances?|calomnies?|invectives?|populisme|problématiques?|"
                       r"inquiétante?s?|alarme|démolition|abusi(?:f|ve)s?|vulgaires?|grossière?s?|méprenez|"
                       r"bonneteau|lamenter|arrière-pensée)\b"),
           (-1, True, r"\bpas d'accord\b|\bne (?:nous |me |vous )?convien(?:t|nent) pas\b|\brien fait\b|"
                      r"\bn'a (?:jamais |toujours pas )?(?:répondu|rien)\b|\baucune réponse\b|"
                      r"\bne (?:sera|serait|serez) pas\b|\bpas la peine\b|\bnon,")],
}
STANCE_RE = {lang: [(pol, fixed, re.compile(p, re.IGNORECASE)) for pol, fixed, p in pats]
             for lang, pats in STANCE.items()}
NEG_BEFORE = re.compile(r"\b(?:not|n't|never|no|nor|pas|jamais|plus|rien|aucune?|sans|ni)\b[^.;,!?]{0,25}$",
                        re.IGNORECASE)
CONTRAST_RE = {"en": re.compile(r"\b(?:but|however|yet)\b", re.IGNORECASE),
               "fr": re.compile(r"\b(?:mais|cependant|pourtant|toutefois|néanmoins)\b", re.IGNORECASE)}

