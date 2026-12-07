"""Build paper.tex from the pre-rewrite paper and the new main text.

    python3 rewrite/assemble.py        (run in the paper directory)

The new sections are rewrite/main.tex and rewrite/tail.tex. Everything else is cut from
rewrite/previous.tex, the paper as it stood before the rewrite of 2026-12-07, by anchor and moved to the appendix with the edits below.
"""

import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
OLD = (HERE / "previous.tex").read_text()


def cut(start: str, end: str, after: str = "") -> str:
    """The text of OLD from ``start`` through the first ``end`` after it."""
    base = OLD.index(after) if after else 0
    i = OLD.index(start, base)
    j = OLD.index(end, i) + len(end)
    return OLD[i:j]


def edit(text: str, pairs: list[tuple[str, str]]) -> str:
    for a, b in pairs:
        assert text.count(a) == 1, (a[:60], text.count(a))
        text = text.replace(a, b)
    return text


def desemi(text: str) -> str:
    """Replace prose semicolons: a comma inside parentheses, a full stop outside."""
    out = []
    for part in re.split(r"(\\begin\{(?:lstlisting|tabular)\}.*?\\end\{(?:lstlisting|tabular)\})", text, flags=re.S):
        if part.startswith(("\\begin{lstlisting}", "\\begin{tabular}")):
            out.append(part)
            continue
        chars, depth, i = list(part), 0, 0
        while i < len(chars):
            ch = chars[i]
            if ch == "\n" and i + 1 < len(chars) and chars[i + 1] == "\n":
                depth = 0
            elif ch == "(":
                depth += 1
            elif ch == ")":
                depth = max(0, depth - 1)
            elif ch == ";" and i + 1 < len(chars) and chars[i + 1] in " \n":
                if depth:
                    chars[i] = ","
                else:
                    chars[i] = "."
                    j = i + 1
                    while j < len(chars) and chars[j] in " \n":
                        j += 1
                    if j < len(chars) and chars[j].islower():
                        chars[j] = chars[j].upper()
            i += 1
        out.append("".join(chars))
    return "".join(out)


# ---------------------------------------------------------------- front matter
head = OLD[: OLD.index("\\newcommand{\\pool}")]
head = edit(head, [("\\usepackage{amsmath,amssymb}", "\\usepackage{amsmath,amssymb,amsthm}")])
macros = OLD[OLD.index("\\newcommand{\\pool}") : OLD.index("\\begin{document}")]
theorems = r"""\newtheorem{theorem}{Theorem}
\newtheorem{proposition}{Proposition}
\newtheorem{lemma}{Lemma}
\newtheorem{corollary}{Corollary}
\newtheorem{conjecture}{Conjecture}
\theoremstyle{definition}
\newtheorem{definition}{Definition}
\newtheorem{postulate}{Postulate}
\newtheorem{remark}{Remark}

"""
abstract = cut("\\begin{document}", "\\end{abstract}")
abstract = edit(abstract, [
    ("DeepSeek-V4.1-Flash-1017, a popular open-source large language model as of December 2026, does\nnot fit in the memory of a high-end consumer machine, even when each of its weights is stored in\n2 bits. Like most current open models it is a mixture of experts, in which every layer holds\nhundreds of small networks and each token uses only a few of them, so that most of the weights\nsit idle at any moment.",
     "Our aim is to run large open mixture-of-experts language models on consumer machines whose\nmemory they exceed. DeepSeek-V4.1-Flash-1017 (DS-4.1-1017 below), a popular open-source model as of December 2026,\ndoes not fit in the memory of a high-end consumer machine even when each of its weights is\nstored in 2 bits. The design of these models leaves room to try,\nbecause every layer holds hundreds of small networks and each token uses only a few of them, so\nthat most of the weights sit idle at any moment."),
])
abstract = abstract[: abstract.index("The formulation yields an order")] + r"""We postulate that error is additive over experts, in a form that fits the measured error of
that model at six memory budgets and predicts a seventh result, and from it we
prove an order for spending memory. Below a \emph{knee}, a precision at which holding an expert
is worth less per byte than refining it, fewer experts at a finer precision are better. Past the
knee, memory should go to more experts until a threshold count is reached, and only then to more
bits for the experts used most. The running system serves the model on a high-end
consumer machine with every expert reachable, and reaching every expert costs no decoding speed
that we could measure against a pruned model of the same size. In simulation it is closer to the full model than that
pruned model at every memory budget we tested, and both that advantage and the change of rank
between experts and bits recur on a second model, which we scored on reference text only. On the first model we also observe a \emph{residency floor}, a
number of experts in memory below which replacing a missing expert broke generated code in a way
that the usual divergence from the full model did not detect, while waiting only for strongly
demanded experts still produced working code, and we conjecture that such a floor is general.
\end{abstract}"""

# ---------------------------------------------------------------- related work, code
related = desemi(cut("\\section{Related work}", "QuIP\\# \\citep{tseng2024quipsharp}."))
related = edit(related, [
    ("Section~\\ref{sec:space}. The formulation adds reach", "Definition~\\ref{def:miss}. The formulation adds reach"),
    ("The re-route rule and\nbackground admission are therefore not our contribution. What we add is the account in which\nthat rule, pruning and quantization become comparable at equal memory, the allocation order\nthat follows, and a construction",
     "The re-route rule and\nbackground admission are therefore not our contribution. What we add is the account in which\nthat rule, pruning and quantization become comparable at equal memory, the order of spending\nthat follows from it, and a construction"),
    ("The formulation adds a condition\non when it pays: after reach, and not below the knee of the code.",
     "Theorem~\\ref{thm:order} adds a condition\non when it pays, which is past the knee of the code and after a threshold count of residents is held."),
])
code = desemi(cut("\\section*{Code availability}", "raw evaluation outputs are not in the repository."))
code = edit(code, [("the session\nlocality measurement (\\texttt{routing.py}) and their outputs.", "the session\nlocality measurement (\\texttt{routing.py}), the test of Postulate~\\ref{post:additive} (\\texttt{postulate.py}) and their outputs.")])

# ---------------------------------------------------------------- appendix pieces
old_app = OLD[OLD.index("\\appendix") :]


def old_section(label: str) -> str:
    """Body of an old appendix section, without its heading and label."""
    i = old_app.index("\\label{" + label + "}") + len("\\label{" + label + "}")
    j = old_app.find("\\FloatBarrier\n\\section{", i)
    if j < 0:
        j = old_app.index("\\FloatBarrier\n\\bibliographystyle")
    return old_app[i:j].strip() + "\n"


measurement = cut("\\paragraph{Measurement.} Quality is the KL divergence", "eleventh domain that we exclude and why.")
measurement = edit(measurement, [
    ("the served system of Section~\\ref{sec:serving} installs later and holds its set fixed while it reads a prompt; Section~\\ref{sec:serving} gives the simulator that timing and reports what it costs. Appendix~\\ref{app:setup} gives the details, including an\neleventh domain that we exclude and why.",
     "the served system installs later and holds its set fixed while it reads a prompt, and Appendix~\\ref{app:serving} gives the simulator that timing and reports what it costs."),
])
accounts = ("\\paragraph{Sizes.} We count 9.2\\,MB for a 2-bit expert, 4.6\\,MB for a residual and "
            "18.8\\,MB for a 4-bit expert. Below, the experiments on the first "
            "model are called the case study.\n")

reach = cut("Two comparisons isolate the value of reach", "Reaching a wide pool is worth more than holding a\nnarrow one.")
reach = edit(reach, [
    ("Two comparisons isolate the value of reach from that of residency. Holding residency at 144 and widening the",
     "\\paragraph{Pool width.} Holding residency at 144 and widening the"),
    (" And 144 residents drawn from the whole pool", " Also, 144 residents drawn from the whole pool"),
    (" Reaching a wide pool is worth more than holding a\nnarrow one.", ""),
])
heldout = cut("\\paragraph{Held-out texts.}", "The price is reads from storage: 2.6 experts admitted per token at 144 residents, and more as memory shrinks.")
heldout = edit(heldout, [
    ("Section~\\ref{sec:admission} returns to this gap.", "Appendix~\\ref{app:admission} returns to this gap."),
])

bits = cut("\\paragraph{A better code at the same bits.}", "($+0.016$ \\ci{-0.059}{+0.118}).")
bits = edit(bits, [
    ("\\paragraph{Above it.}", "\\paragraph{Above the knee.}"),
    ("The third statement of the order is not contradicted:", "Prediction 3 is not contradicted:"),
    ("The choice of experts is again not separable; the precision is.", "The choice of experts is again not separable, and the precision is."),
    ("Appendix~\\ref{app:bits} gives every\nconfiguration.", "Table~\\ref{tab:bits} gives every\nconfiguration."),
])

admission = cut("\\begin{figure}[ht]\n  \\centering\n  \\includegraphics[width=0.8\\linewidth]{fig-admission.pdf}", "than on the admission\nrule.")
admission = edit(admission, [("(Appendix~\\ref{app:admission})", "(below)")])

serving = cut("We implemented the construction of Section~\\ref{sec:switch} inside", "and we have not measured by how much.")
serving = edit(serving, [
    ("Section~\\ref{sec:headtohead} compares accuracy and speed with another runtime and build on a coding benchmark; the wait rules of our own code path are measured in Section~\\ref{sec:dial}.",
     "Appendix~\\ref{sec:headtohead} compares accuracy and speed with another runtime and build on a coding benchmark, and the wait rules of our own code path are measured in Appendix~\\ref{app:floor}."),
    ("(Appendix~\\ref{app:serving})", "(below)"),
    (" Appendix~\\ref{app:serving} has the details.", ""),
    ("(1{,}431 of 6{,}647 in the first)", ""),
])
serving = serving.replace("it wanted , and", "it wanted, and")
serving += (" Among starting residents not yet demanded, the simulator also evicts the highest ranked first "
            "and the running system the lowest, and we did not measure the effect.")

generation = cut("KL is measured with the full model's context forced at every position.", "Section~\\ref{sec:dial} tests one.")
generation = edit(generation, [("Section~\\ref{sec:dial} tests one.", "the next paragraphs test one.")])
dial = cut("Re-routing and waiting are the two ends of one setting.", "5.5\\,GB of other processes' pages were in swap throughout.")
dial = edit(dial, [
    ("Two things qualify the speeds. First, most of the cost", "Most of the cost"),
    ("would avoid most of that cost. Second, each row\nis one run, and Section~\\ref{sec:serving} found",
     "would avoid most of that cost. Each row\nis also one run, and Appendix~\\ref{app:serving} found"),
    ("The floor is therefore a property of the miss rule and not of the budget. A machine with room\nfor 73 residents per layer, 19\\% of the pool, serves the whole model's output exactly at 6 tokens\nper second or working code at 16.5, and the choice is one setting. What the table does not show is\na real 64\\,GB machine:",
     "A machine with room\nfor 73 residents per layer, 19\\% of the pool, therefore serves the whole model's output exactly at 6 tokens\nper second or working code at 16.5. The table does not show\na real 64\\,GB machine:"),
])

headtohead = cut("We last ran a downstream benchmark on the laptop itself", "and we report no llama.cpp result for the smaller machines.")
headtohead = edit(headtohead, [
    ("We last ran a downstream benchmark on the laptop itself:", "We ran a downstream benchmark on the same machine:"),
    ("Two results (Table~\\ref{tab:headtohead}). First, at equal resident count and equal codes, admission matters:",
     "At equal resident count and equal codes, admission matters (Table~\\ref{tab:headtohead}):"),
    ("over 50 problems rather than one request. Second, the pruned build", "over 50 problems. The pruned build"),
    (" Length is the clearer signal than the pass count.", ""),
])

second = cut("To see whether the central comparison survives a change of model", "passes through that implementation.")
second = edit(second, [
    ("We disclose an error here. Our\nfirst run", "Our\nfirst run"),
    ("Two things differ from the case study, and both make residency cost more here. The first is\ntraffic. Eight active experts",
     "Residency costs more on this model than in the case study. Admission traffic is higher. Eight active experts"),
    ("and on how fast storage is; it is not a constant.", "and on how fast storage is."),
    ("The second is session locality, condition (ii) of Section~\\ref{sec:principle}. A fixed set",
     "Session locality, condition (ii) of Section~\\ref{sec:principle}, is also weaker. A fixed set"),
])

listing_policy = cut("\\begin{lstlisting}[float=t, language=Python, caption={The admission loop", "\\end{lstlisting}")
switch = cut("\\begin{figure}[ht]\n  \\centering\n  \\includegraphics[width=0.86\\linewidth]{fig-timeline.pdf}", "\\end{lstlisting}")
switch = edit(switch, [
    ("Listing~\\ref{lst:switch} shows these rules in our implementation",
     "Listing~\\ref{lst:policy} is the admission loop of the simulator for one layer of one text (from \\src{scripts/runpod/v41_reap/local_eval.py}). Listing~\\ref{lst:switch} shows the ordering rules of Section~\\ref{sec:switch} in our implementation"),
    ("Appendix~\\ref{app:code} gives the kernel that takes both selections from one set of scores.",
     "Listing~\\ref{lst:kernel} is the kernel that takes both selections from one set of scores."),
])


def sec(title: str, labels: list[str], *parts: str) -> str:
    body = "\n\n".join(desemi(p.strip()) for p in parts)
    return "\\FloatBarrier\n\\section{" + title + "}\n" + "".join("\\label{" + l + "}\n" for l in labels) + "\n" + body + "\n\n"


appendix = "\\appendix\n\n" + "".join([
    sec("Setup details", ["app:setup"], accounts, measurement,
        old_section("app:setup").replace("(Section~\\ref{sec:serving})", "(Appendix~\\ref{app:serving})")),
    sec("Reach: pool width, held-out texts and domains", ["app:reach"], reach, heldout),
    sec("Residents against bits", ["app:bits"], bits, old_section("app:bits")),
    sec("Admission and the initial set", ["app:admission", "sec:admission"], admission, old_section("app:admission")),
    sec("Serving details", ["app:serving"], serving, old_section("app:serving")),
    sec("The residency floor and the dial", ["app:floor"], generation, dial),
    sec("A coding benchmark on one machine", ["sec:headtohead"], headtohead),
    sec("The second model", ["app:second", "sec:second"], second),
    sec("Implementation excerpts", ["app:code"], switch, listing_policy, old_section("app:code")),
])

main = (HERE / "main.tex").read_text()
tail = (HERE / "tail.tex").read_text()

paper = (head + macros + theorems + abstract + "\n\n" + main + "\n" + related + "\n\n" + tail + "\n"
         + code + "\n\n" + appendix + "\\FloatBarrier\n\\bibliographystyle{plainnat}\n\\bibliography{refs}\n\n\\end{document}\n")
FULL, SHORT = "DeepSeek-V4.1-Flash-1017", "DS-4.1-1017"
keep = [FULL + " (" + SHORT, FULL + "\n  \\citep{deepseek2026v41flash} and Kimi"]  # definitions, and Figure 1's own label
for n, k in enumerate(keep):
    assert k in paper, k
    paper = paper.replace(k, k.replace(FULL, f"@@{n}@@"))
paper = paper.replace(FULL, SHORT)
for n, k in enumerate(keep):
    paper = paper.replace(f"@@{n}@@", FULL)
(HERE.parent / "paper.tex").write_text(paper)
print(len(paper.splitlines()), "lines")
