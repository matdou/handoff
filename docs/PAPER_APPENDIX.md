# Paper appendix

The data of the paper's appendix (`paper_v3/main.tex`, "A Novel Task, Its Notes, and a Later Task"): one task of
the MaC&TTD run on DDXPlus, first stream (seed 0), its notes, and a later task that reads them. Numbers as of 2026-12-07.
The paper's tables are in [PAPER_RESULTS.md](PAPER_RESULTS.md).

## The two tasks

Position: the task's place in the stream. P(yes): the reranker's probability that the closest stored task's notes
apply (under 0.5, the task is new and goes to the teacher).

|  | Position | P(yes) | Answer served | Answer not served | Gold |
|---|---|---|---|---|---|
| Novel task | 60 | 0.10 | Bronchiolitis (the teacher) | Bronchospasm / acute asthma exacerbation (the student's own attempt) | Bronchiolitis |
| Later task | 235 | 1.00 | Bronchiolitis (the student, with the notes) | Bronchospasm / acute asthma exacerbation (the student without memory) | Bronchiolitis |

## The notes the student wrote from the novel task

| Note | When to use it |
|---|---|
| Age-Specific Respiratory Differential in Infants | Use this when diagnosing acute respiratory distress in children under two years old, especially if preceded by an upper respiratory infection. |
| Distinguishing Primary Viral vs. Chronic Respiratory Conditions | Use this when symptoms overlap between an acute infectious process and a chronic respiratory disorder. |

## Later tasks that read these notes

| Later tasks that retrieved them | Right with the notes | Right without memory |
|---|:-:|:-:|
| 15 | 15 | 11 |
