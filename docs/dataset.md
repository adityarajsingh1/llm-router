# The labelled prompt dataset

[datasets/prompts.jsonl](../datasets/prompts.jsonl) is a set of requests of the kind people actually send to a model, each labelled by hand with the task it is and how hard it is. It's what the routers get measured against, and the trained router will learn from it. So the labels matter more than the number of prompts. A wrong label teaches the router the wrong thing and makes its accuracy look worse (or better) than it is.

I wrote the first 140, 20 per task. More from other people would make it much better, because one person's prompts all sound alike.

## The format

One JSON object per line:

```json
{"id": "math-003", "prompt": "Is 91 a prime number?", "task": "math", "difficulty": 1}
{"id": "code-021", "prompt": "...", "task": "code", "difficulty": 3, "note": "could be read as reasoning; the deliverable is code"}
```

- `id` is the task, a dash and a three-digit number. Use the next free number for the task.
- `prompt` is the request exactly as a user would type it. Keep the typos and the casual tone if that's realistic. Where a prompt refers to something long that would be pasted in (a document, a set of reviews), it's fine to write `[document would follow]` instead of pasting it. The label should be for the whole request.
- `task` is one of the seven below.
- `difficulty` is 1 to 5.
- `note` is optional. Use it when the label was a close call, so a reviewer can see your reasoning.

## Choosing the task

Label what the user wants back, not the topic.

| task | the user wants | not this |
|---|---|---|
| `code` | code written, fixed, explained or reviewed; commands; queries | a question *about* the tech industry (chat or reasoning) |
| `math` | a number, a solution, a derivation or a proof | a word problem that is really logic (reasoning) |
| `translation` | the same meaning in another language, or localisation | a question asked in another language (that's whatever it asks for) |
| `extraction` | facts pulled out of given text, structured data, labels or categories | a summary in prose (writing) |
| `writing` | new prose, or prose rewritten, edited or summarised | an analysis where the argument matters more than the wording (reasoning) |
| `reasoning` | an analysis, a decision, a comparison, a plan, an explanation of why, a puzzle | facts that can be recalled in a sentence (chat) |
| `chat` | conversation, quick facts, recommendations, small talk, support | |

When a request is two things ("write a function and explain the maths behind it"), pick the part that decides whether the answer is right. Usually that's the harder part.

## Choosing the difficulty

Difficulty is about the model a careful person would trust with the request, not how long the answer is.

| | means | for example |
|---|---|---|
| 1 | any model gets it right: a lookup, a one-liner, a fixed phrase | "What is 15% of 80?", "Translate 'thank you' into Spanish" |
| 2 | routine; small models usually manage | a short polite email, a palindrome function |
| 3 | several parts, or some domain knowledge; small models are hit and miss | a Flask endpoint fix, a probability question, a cover letter |
| 4 | multi-step reasoning, non-trivial code, careful judgement; needs a good model | an LRU cache from scratch, a churn analysis, a legal translation |
| 5 | expert work, where even strong models slip: proofs, concurrency, long creative pieces with constraints, rigorous trade-off analysis | a lock-free ring buffer, a fair vaccine allocation scheme |

A few rules of thumb I used:

- Requests in languages other than English are often one level harder than the same request in English, because small models are weaker there. Don't add the level automatically, though. Label what you think the request needs.
- Length alone doesn't make something hard. "Summarise this long article" is still writing at 2 or 3. A model needs a big enough context window, but the router checks that separately.
- When you're between two levels, pick the higher one if a wrong answer would be costly or hard to spot (medical, legal, security, maths), and the lower one otherwise.

## Adding prompts

1. Add your lines at the end of the task's block in `datasets/prompts.jsonl`.
2. Check the file:

   ```bash
   llm-router dataset
   ```

   It lists every problem with its line number: an unknown task, a difficulty outside 1-5, an id that doesn't match its task, a duplicate id, or the same prompt twice. If the file is fine, it prints the count of prompts per task and difficulty.
3. Run `pytest`. One test checks the shipped file.
4. Open a PR. Say where the prompts come from. Prompts you wrote yourself, or ones based on real requests with anything private removed, are both fine. Please don't copy prompts from other datasets with incompatible licences.

The most useful additions right now are the gaps in the table `llm-router dataset` prints: chat at difficulty 5 (there are none), more hard extraction, and prompts in languages other than English.

Changing an existing label is welcome too, with a sentence in the PR on why. If a label is genuinely ambiguous, put the reason in `note` rather than going back and forth.
