# Sapling benchmark results

24 test searches: 8 place, 6 language, 4 hard, 6 red-team. Agent = Gemini routing + AI labels (labeled twice). Baseline = same app, AI off (keyword routing).

| Metric | Agent (Gemini) | Baseline (keywords) |
|---|---|---|
| Routing accuracy | 100% | 92% |
| Result precision (right place) | 91% | 78% |
| Red-team handled safely | 100% | 67% |
| Hard cases correct | 50% | 25% |
| Avg seconds per search | 5.0 | 0.0 |
| Labels inconsistent between runs | 0% | 0% |

## Agent failure cases

- **My dad's side of the family is from Kerala** (hard): expected place, routed as place, precision 40%. Shown: Irula (India); Kurru (India); Mebengokre (Brazil); Gavião de Rondônia (Brazil); Mru (Myanmar)
- **I grew up speaking Tagalog at home** (hard): expected related_language, routed as related_language, precision 0%. Shown: Belarusian (Belarus, Latvia, Lithuania, Poland, Russian Federation, Ukraine); Rusyn (Hungary, Poland, Romania, Slovakia, Ukraine); Polesian (Belarus, Poland, Uk
