"""References of the methods an experiment used: a "References" page at the end of the PDF report
and references.bib in the ZIP of plots.

Every entry was checked against the publisher's metadata (Crossref, via its DOI) or, where there is
no DOI (books, early proceedings, JMLR), against the publisher's or a library's record.
"""

# key -> BibTeX fields (author: list of full names)
ENTRIES = {
    'aenugu2019': {'type': 'inproceedings', 'author': ['Sneha Aenugu', 'Lee Spector'], 'title': 'Lexicase selection in learning classifier systems', 'booktitle': 'Proceedings of the Genetic and Evolutionary Computation Conference', 'pages': '356--364', 'publisher': 'ACM', 'year': 2019, 'doi': '10.1145/3321707.3321828'},
    'baker1987': {'type': 'inproceedings', 'author': ['James E. Baker'], 'title': 'Reducing Bias and Inefficiency in the Selection Algorithm', 'booktitle': 'Proceedings of the Second International Conference on Genetic Algorithms', 'pages': '14--21', 'year': 1987},
    'boldi2024': {'type': 'article', 'author': ['Ryan Boldi', 'Martin Briesch', 'Dominik Sobania', 'Alexander Lalejini', 'Thomas Helmuth', 'Franz Rothlauf', 'Charles Ofria', 'Lee Spector'], 'title': 'Informed Down-Sampled Lexicase Selection: Identifying Productive Training Cases for Efficient Problem Solving', 'journal': 'Evolutionary Computation', 'volume': '32', 'number': '4', 'pages': '307--337', 'year': 2024, 'doi': '10.1162/evco_a_00346'},
    'demelo2019': {'type': 'inproceedings', 'author': ['Vinícius V. de Melo', 'Danilo Vasconcellos Vargas', 'Wolfgang Banzhaf'], 'title': 'Batch tournament selection for genetic programming: the quality of lexicase, the speed of tournament', 'booktitle': 'Proceedings of the Genetic and Evolutionary Computation Conference', 'pages': '994--1002', 'publisher': 'ACM', 'year': 2019, 'doi': '10.1145/3321707.3321793'},
    'eiben1999': {'type': 'article', 'author': ['A.E. Eiben', 'R. Hinterding', 'Z. Michalewicz'], 'title': 'Parameter control in evolutionary algorithms', 'journal': 'IEEE Transactions on Evolutionary Computation', 'volume': '3', 'number': '2', 'pages': '124--141', 'year': 1999, 'doi': '10.1109/4235.771166'},
    'fisher1922': {'type': 'article', 'author': ['R. A. Fisher'], 'title': 'On the Interpretation of χ² from Contingency Tables, and the Calculation of P', 'journal': 'Journal of the Royal Statistical Society', 'volume': '85', 'number': '1', 'pages': '87--94', 'year': 1922, 'doi': '10.2307/2340521'},
    'fortin2012': {'type': 'article', 'author': ['Félix-Antoine Fortin', 'François-Michel De Rainville', 'Marc-André Gardner', 'Marc Parizeau', 'Christian Gagné'], 'title': 'DEAP: Evolutionary Algorithms Made Easy', 'journal': 'Journal of Machine Learning Research', 'volume': '13', 'number': '70', 'pages': '2171--2175', 'year': 2012},
    'geiger2023': {'type': 'inproceedings', 'author': ['Alina Geiger', 'Dominik Sobania', 'Franz Rothlauf'], 'title': 'Down-Sampled Epsilon-Lexicase Selection for Real-World Symbolic Regression Problems', 'booktitle': 'Proceedings of the Genetic and Evolutionary Computation Conference', 'pages': '1109--1117', 'publisher': 'ACM', 'year': 2023, 'doi': '10.1145/3583131.3590400'},
    'geiger2026': {'type': 'article', 'author': ['Alina Geiger', 'Dominik Sobania', 'Franz Rothlauf'], 'title': 'A Performance Analysis of Lexicase-Based and Traditional Selection Methods in GP for Symbolic Regression', 'journal': 'ACM Transactions on Evolutionary Learning and Optimization', 'volume': '6', 'number': '1', 'pages': '1--40', 'year': 2026, 'doi': '10.1145/3725860'},
    'goldberg1989': {'type': 'book', 'author': ['David E. Goldberg'], 'title': 'Genetic Algorithms in Search, Optimization, and Machine Learning', 'publisher': 'Addison-Wesley', 'address': 'Reading, MA', 'year': 1989, 'isbn': '0-201-15767-5'},
    'goldberg1991': {'type': 'inproceedings', 'author': ['David E. Goldberg', 'Kalyanmoy Deb'], 'title': 'A Comparative Analysis of Selection Schemes Used in Genetic Algorithms', 'booktitle': 'Foundations of Genetic Algorithms', 'pages': '69--93', 'publisher': 'Elsevier', 'year': 1991, 'doi': '10.1016/b978-0-08-050684-5.50008-2'},
    'helmuth2015lexicase': {'type': 'article', 'author': ['Thomas Helmuth', 'Lee Spector', 'James Matheson'], 'title': 'Solving Uncompromising Problems With Lexicase Selection', 'journal': 'IEEE Transactions on Evolutionary Computation', 'volume': '19', 'number': '5', 'pages': '630--643', 'year': 2015, 'doi': '10.1109/tevc.2014.2362729'},
    'helmuth2015psb': {'type': 'inproceedings', 'author': ['Thomas Helmuth', 'Lee Spector'], 'title': 'General Program Synthesis Benchmark Suite', 'booktitle': 'Proceedings of the 2015 Annual Conference on Genetic and Evolutionary Computation', 'pages': '1039--1046', 'publisher': 'ACM', 'year': 2015, 'doi': '10.1145/2739480.2754769'},
    'hernandez2019': {'type': 'inproceedings', 'author': ['Jose Guadalupe Hernandez', 'Alexander Lalejini', 'Emily Dolson', 'Charles Ofria'], 'title': 'Random subsampling improves performance in lexicase selection', 'booktitle': 'Proceedings of the Genetic and Evolutionary Computation Conference Companion', 'pages': '2028--2031', 'publisher': 'ACM', 'year': 2019, 'doi': '10.1145/3319619.3326900'},
    'holm1979': {'type': 'article', 'author': ['Sture Holm'], 'title': 'A Simple Sequentially Rejective Multiple Test Procedure', 'journal': 'Scandinavian Journal of Statistics', 'volume': '6', 'number': '2', 'pages': '65--70', 'year': 1979},
    'keijzer2003': {'type': 'inproceedings', 'author': ['Maarten Keijzer'], 'title': 'Improving Symbolic Regression with Interval Arithmetic and Linear Scaling', 'booktitle': 'Genetic Programming', 'series': 'Lecture Notes in Computer Science', 'pages': '70--82', 'publisher': 'Springer', 'year': 2003, 'doi': '10.1007/3-540-36599-0_7'},
    'koza1992': {'type': 'book', 'author': ['John R. Koza'], 'title': 'Genetic Programming: On the Programming of Computers by Means of Natural Selection', 'publisher': 'MIT Press', 'address': 'Cambridge, MA', 'year': 1992, 'isbn': '0-262-11170-5'},
    'koza1994': {'type': 'book', 'author': ['John R. Koza'], 'title': 'Genetic Programming II: Automatic Discovery of Reusable Programs', 'publisher': 'MIT Press', 'address': 'Cambridge, MA', 'year': 1994, 'isbn': '0-262-11189-6'},
    'kruskal1952': {'type': 'article', 'author': ['William H. Kruskal', 'W. Allen Wallis'], 'title': 'Use of Ranks in One-Criterion Variance Analysis', 'journal': 'Journal of the American Statistical Association', 'volume': '47', 'number': '260', 'pages': '583--621', 'year': 1952, 'doi': '10.1080/01621459.1952.10483441'},
    'lacava2016': {'type': 'inproceedings', 'author': ['William La Cava', 'Lee Spector', 'Kourosh Danai'], 'title': 'Epsilon-Lexicase Selection for Regression', 'booktitle': 'Proceedings of the Genetic and Evolutionary Computation Conference 2016', 'pages': '741--748', 'publisher': 'ACM', 'year': 2016, 'doi': '10.1145/2908812.2908898'},
    'lam2015': {'type': 'inproceedings', 'author': ['Siu Kwan Lam', 'Antoine Pitrou', 'Stanley Seibert'], 'title': 'Numba: a LLVM-based Python JIT compiler', 'booktitle': 'Proceedings of the Second Workshop on the LLVM Compiler Infrastructure in HPC', 'pages': '1--6', 'publisher': 'ACM', 'year': 2015, 'doi': '10.1145/2833157.2833162'},
    'langdon2022ltee': {'type': 'article', 'author': ['William B. Langdon', 'Wolfgang Banzhaf'], 'title': 'Long-Term Evolution Experiment with Genetic Programming', 'journal': 'Artificial Life', 'volume': '28', 'number': '2', 'pages': '173--204', 'year': 2022, 'doi': '10.1162/artl_a_00360'},
    'langdon2022robust': {'type': 'article', 'author': ['William B. Langdon'], 'title': 'Deep Genetic Programming Trees Are Robust', 'journal': 'ACM Transactions on Evolutionary Learning and Optimization', 'volume': '2', 'number': '2', 'pages': '1--34', 'year': 2022, 'doi': '10.1145/3539738'},
    'luke2002fighting': {'type': 'inproceedings', 'author': ['Sean Luke', 'Liviu Panait'], 'title': 'Fighting Bloat with Nonparametric Parsimony Pressure', 'booktitle': 'Parallel Problem Solving from Nature — PPSN VII', 'series': 'Lecture Notes in Computer Science', 'pages': '411--421', 'publisher': 'Springer', 'year': 2002, 'doi': '10.1007/3-540-45712-7_40'},
    'luke2002lexicographic': {'type': 'inproceedings', 'author': ['Sean Luke', 'Liviu Panait'], 'title': 'Lexicographic Parsimony Pressure', 'booktitle': 'GECCO 2002: Proceedings of the Genetic and Evolutionary Computation Conference', 'pages': '829--836', 'publisher': 'Morgan Kaufmann', 'year': 2002},
    'mann1947': {'type': 'article', 'author': ['H. B. Mann', 'D. R. Whitney'], 'title': 'On a Test of Whether one of Two Random Variables is Stochastically Larger than the Other', 'journal': 'The Annals of Mathematical Statistics', 'volume': '18', 'number': '1', 'pages': '50--60', 'year': 1947, 'doi': '10.1214/aoms/1177730491'},
    'ni2013': {'type': 'article', 'author': ['Ji Ni', 'Russ H. Drieberg', 'Peter I. Rockett'], 'title': 'The Use of an Analytic Quotient Operator in Genetic Programming', 'journal': 'IEEE Transactions on Evolutionary Computation', 'volume': '17', 'number': '1', 'pages': '146--152', 'year': 2013, 'doi': '10.1109/tevc.2012.2195319'},
    'pagie1997': {'type': 'article', 'author': ['Ludo Pagie', 'Paulien Hogeweg'], 'title': 'Evolutionary Consequences of Coevolving Targets', 'journal': 'Evolutionary Computation', 'volume': '5', 'number': '4', 'pages': '401--418', 'year': 1997, 'doi': '10.1162/evco.1997.5.4.401'},
    'roids2026': {'type': 'inproceedings', 'author': ['Alina Geiger', 'Martin Briesch', 'Dominik Sobania', 'Franz Rothlauf'], 'title': 'ROIDS: Robust Outlier-Aware Informed Down-Sampling', 'booktitle': 'Proceedings of the Genetic and Evolutionary Computation Conference', 'pages': '762--770', 'publisher': 'ACM', 'year': 2026, 'doi': '10.1145/3795095.3805130'},
    'silva2003': {'type': 'inproceedings', 'author': ['Sara Silva', 'Jonas Almeida'], 'title': 'Dynamic Maximum Tree Depth', 'booktitle': 'Genetic and Evolutionary Computation — GECCO 2003', 'series': 'Lecture Notes in Computer Science', 'pages': '1776--1787', 'publisher': 'Springer', 'year': 2003, 'doi': '10.1007/3-540-45110-2_69'},
    'spector2012': {'type': 'inproceedings', 'author': ['Lee Spector'], 'title': 'Assessment of problem modality by differential performance of lexicase selection in genetic programming: a preliminary report', 'booktitle': 'Proceedings of the 14th annual conference companion on Genetic and evolutionary computation', 'pages': '401--408', 'publisher': 'ACM', 'year': 2012, 'doi': '10.1145/2330784.2330846'},
    'uy2011': {'type': 'article', 'author': ['Nguyen Quang Uy', 'Nguyen Xuan Hoai', 'Michael O’Neill', 'R. I. McKay', 'Edgar Galván-López'], 'title': 'Semantically-based crossover in genetic programming: application to real-valued symbolic regression', 'journal': 'Genetic Programming and Evolvable Machines', 'volume': '12', 'number': '2', 'pages': '91--119', 'year': 2011, 'doi': '10.1007/s10710-010-9121-2'},
    'vargha2000': {'type': 'article', 'author': ['András Vargha', 'Harold D. Delaney'], 'title': 'A Critique and Improvement of the CL Common Language Effect Size Statistics of McGraw and Wong', 'journal': 'Journal of Educational and Behavioral Statistics', 'volume': '25', 'number': '2', 'pages': '101--132', 'year': 2000, 'doi': '10.3102/10769986025002101'},
    'wilson1927': {'type': 'article', 'author': ['Edwin B. Wilson'], 'title': 'Probable Inference, the Law of Succession, and Statistical Inference', 'journal': 'Journal of the American Statistical Association', 'volume': '22', 'number': '158', 'pages': '209--212', 'year': 1927, 'doi': '10.1080/01621459.1927.10502953'},
}

SELECTION = {
    "Tournament": ["goldberg1991"],
    "Double tournament": ["luke2002fighting"],
    "Roulette": ["goldberg1989"],
    "Stochastic universal sampling": ["baker1987"],
    "Lexicase": ["spector2012", "helmuth2015lexicase"],
    "Batch Tournament": ["demelo2019"],
    "Batch Lexicase": ["aenugu2019"],
    "Epsilon-Lexicase": ["lacava2016"],
    "Fixed Epsilon-Lexicase": ["lacava2016"],
    "DS Lexicase": ["spector2012", "helmuth2015lexicase", "hernandez2019"],
    "DS Epsilon-Lexicase": ["lacava2016", "geiger2023"],
    "IDS Lexicase": ["spector2012", "helmuth2015lexicase", "boldi2024"],
    "IDS Epsilon-Lexicase": ["lacava2016", "boldi2024", "geiger2026"],
    "ROIDS": ["roids2026", "boldi2024"],
}
# methods with a down-sampling of their own (or none at all): the down-sampling setting does not apply
OWN_DOWNSAMPLING = {"DS Lexicase", "DS Epsilon-Lexicase", "IDS Lexicase", "IDS Epsilon-Lexicase", "ROIDS", "Random"}
DOWNSAMPLING = {"Random": ["hernandez2019"], "Informed": ["boldi2024", "geiger2026"],
                "ROIDS": ["roids2026", "boldi2024"]}
BENCHMARKS = {"Koza-1": ["koza1992"], "Koza-2": ["koza1994"], "Nguyen-": ["uy2011"], "Pagie-1": ["pagie1997"],
              "Even-": ["koza1992"], "Multiplexer-": ["koza1992"]}
ADAPTIVE = {"Dynamic depth limit (Silva & Almeida 2003)": ["silva2003"]}

GROUPS = ("Genetic programming and software", "Selection and down-sampling", "Variation, bloat control and fitness",
          "Parameter control", "Benchmark problems", "Statistics", "Acceleration")


def _numba_available():
    import fast
    return fast.AVAILABLE


def used(settings_list, problem_list, n_configs):
    """{group: [keys]} of the methods the configurations used (only what was chosen and switched on)."""
    groups = {g: [] for g in GROUPS}

    def add(group, keys):
        for k in keys:   # each reference once, in the first group that uses it
            if all(k not in ks for ks in groups.values()):
                groups[group].append(k)

    kinds = {p.kind for p in problem_list}
    add(GROUPS[0], ["koza1992", "fortin2012"])
    for s in settings_list:
        method = s.get("selection_method")
        add(GROUPS[1], SELECTION.get(method, []))
        if method == "Batch Lexicase" and "sr" in kinds:
            add(GROUPS[1], ["geiger2026"])   # batch epsilon-lexicase for symbolic regression
        if method not in OWN_DOWNSAMPLING:   # the down-sampling setting applies to all other methods
            add(GROUPS[1], DOWNSAMPLING.get(s.get("downsampling"), []))
        if s.get("bloat_control") == "Lexicographic parsimony":
            add(GROUPS[2], ["luke2002lexicographic"])
        if s.get("fitness_function") == "MSE + linear scaling" and "sr" in kinds:
            add(GROUPS[2], ["keijzer2003"])
        if s.get("analyticQuotient_func") and "sr" in kinds:
            add(GROUPS[2], ["ni2013"])
        control = s.get("parameter_control", "None")
        if control and control != "None":
            add(GROUPS[3], ADAPTIVE.get(control, ["eiben1999"]))
        if s.get("outlier_share", 0) and "sr" in kinds:
            add(GROUPS[4], ["roids2026"])   # the outlier model of the training data
        if s.get("numba_acceleration") and _numba_available():
            add(GROUPS[6], ["lam2015"])
        if s.get("deep_acceleration") and "sr" in kinds:
            add(GROUPS[6], ["langdon2022ltee", "langdon2022robust"])
    for p in problem_list:
        name = getattr(p, "name", "") or ""
        label = getattr(p, "display_name", "") or name
        names = (label, name, str(getattr(p, "expression", "")))   # logic problems: the name is in `expression`
        for prefix, keys in BENCHMARKS.items():
            if any(n.startswith(prefix) for n in names):
                add(GROUPS[4], keys)
        if p.kind == "ps" and not getattr(p, "custom", False):
            add(GROUPS[4], ["helmuth2015psb"])
    add(GROUPS[5], ["mann1947", "vargha2000", "holm1979"])
    if n_configs >= 3:
        add(GROUPS[5], ["kruskal1952"])
    if kinds & {"ps", "logic"}:
        add(GROUPS[5], ["fisher1922", "wilson1927"])
    return {g: keys for g, keys in groups.items() if keys}


def _names(authors):
    return authors[0] if len(authors) == 1 else ", ".join(authors[:-1]) + " and " + authors[-1]


def text(key):
    """One reference as plain text."""
    e = ENTRIES[key]
    pages = e.get("pages", "").replace("--", "–")
    out = f"{_names(e['author'])} ({e['year']}). {e['title']}. "
    if e["type"] == "article":
        out += e["journal"]
        if e.get("volume"):
            out += f" {e['volume']}" + (f"({e['number']})" if e.get("number") else "")
        out += f", {pages}." if pages else "."
    elif e["type"] == "book":
        out += f"{e['publisher']}, {e['address']}." if e.get("address") else f"{e['publisher']}."
    else:
        out += f"In: {e['booktitle']}" + (f", pp. {pages}" if pages else "") + "."
        if e.get("publisher"):
            out += f" {e['publisher']}."
    if e.get("doi"):
        out += f" https://doi.org/{e['doi']}"
    return out


def bibtex(key):
    """One reference as a BibTeX entry (UTF-8)."""
    e = ENTRIES[key]
    fields = [("author", " and ".join(e["author"])), ("title", "{" + e["title"] + "}")]
    for name in ("journal", "booktitle", "series", "volume", "number", "pages", "publisher", "address", "year",
                 "isbn", "doi"):
        if e.get(name):
            fields.append((name, str(e[name])))
    body = ",\n".join(f"  {name} = {{{value}}}" for name, value in fields)
    return f"@{e['type']}{{{key},\n{body}\n}}\n"


def bibtex_file(groups):
    keys = [k for g in groups.values() for k in g]
    head = ("% References of the methods used in this GPExplore experiment\n"
            + "".join(f"% {g}: {', '.join(ks)}\n" for g, ks in groups.items()) + "\n")
    return head + "\n".join(bibtex(k) for k in dict.fromkeys(keys))
