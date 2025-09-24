# Short answers

1) If you only had 200 labeled replies, how would you improve the model without collecting thousands more?

- Use data augmentation (paraphrasing/back-translation), fine-tune a pretrained transformer with careful regularization, and apply active learning / weak supervision to expand labels cheaply.

2) How would you ensure your reply classifier doesn’t produce biased or unsafe outputs in production?

- Audit and balance training data, add input sanitization, use confidence thresholds and human review for low-confidence predictions, and continuously monitor model outputs.

3) Prompt design for personalized cold openers?

- Provide structured context (role, company, recent fact), few-shot exemplars, explicit constraints (tone, length), and post-filter hallucinations or generic phrases.
