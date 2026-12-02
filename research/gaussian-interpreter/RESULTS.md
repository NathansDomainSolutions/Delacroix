# Raw results

Output of `geometry_vs_syntax.py` and `next_word.py` on the two training texts
(120 neurons, the default exclude list, seed 7). Runs are deterministic.

## The_Green_Mile

```
text: 8103 sentences, 50693 content tokens; 120 neurons, 10 real dims
space: warp 1.005, imaginary axes 5, first 10 dims hold 20.4% of real variance

A. Smoothness: predict each word's mean position in its sentences (0 = start, 1 = end)
   leave-one-out R^2  geometry 0.039 | frequency only 0.008 | both 0.094
   shuffled-position null: mean 0.054, 99th pct 0.211, p = 0.535
   sentence-early words: jingles, stood, took, looked, found, probably, moment, sat
   sentence-late words:  face, prison, voice, chair, life, cell, mile, mr

B. Flow: do sentences move one way through the space?
   9190 steps; |mean step| = 1.39 units (random-reversal 99th pct 0.66); p = 0.0005
   'start' pole: percy, think, know, dean, knew, harry, wetmore, want
   'end' pole:   two, face, side, white, bunk, sat, green, mile
   correlation of arrow projection with mean sentence position: 0.28

C. Next content word on held-out text (last 20% of sentences)
   1574 held-out steps, 119 candidates each
   frequency only                                median rank  34.0   top-10 hit 21.3%
   Gaussian around current word                  median rank  38.0   top-10 hit 22.9%
   linear-Gaussian transition (Kalman-style)     median rank  49.0   top-10 hit 14.9%
   bigram table (memorized, 120x120 counts)      median rank  20.0   top-10 hit 37.9%

space from training text only; 1543 held-out steps; tuned beta=0.0005, h=40, mix=0.5
  frequency only                                       median rank  32.0  top-10 23.1%  6.682 bits/word
  Gaussian around current word (full distances)        median rank  30.0  top-10 26.1%  6.495 bits/word
  bigram table (memorized)                             median rank  19.0  top-10 37.7%  6.480 bits/word
  bigram + Gaussian-kernel smoothing in Galileo space  median rank  29.0  top-10 29.0%  6.399 bits/word

Mantel test, position-habit difference vs Galileo distance: r = -0.011, null 99th pct 0.060, p = 0.6457
```

## Geralds_Game

```
text: 6688 sentences, 49900 content tokens; 120 neurons, 10 real dims
space: warp 1.235, imaginary axes 37, first 10 dims hold 29.3% of real variance

A. Smoothness: predict each word's mean position in its sentences (0 = start, 1 = end)
   leave-one-out R^2  geometry 0.187 | frequency only -0.000 | both 0.187
   shuffled-position null: mean 0.101, 99th pct 0.296, p = 0.139
   sentence-early words: tried, jessie, looked, brandon, took, fact, gerald, suddenly
   sentence-late words:  day, house, handcuffs, night, feet, life, place, floor

B. Flow: do sentences move one way through the space?
   7889 steps; |mean step| = 1.67 units (random-reversal 99th pct 0.86); p = 0.0005
   'start' pole: voice, ruth, jessie, know, want, think, mind, better
   'end' pole:   end, dark, side, standing, fingers, glass, left, shelf
   correlation of arrow projection with mean sentence position: 0.38

C. Next content word on held-out text (last 20% of sentences)
   1661 held-out steps, 119 candidates each
   frequency only                                median rank  41.0   top-10 hit 19.1%
   Gaussian around current word                  median rank  35.0   top-10 hit 23.7%
   linear-Gaussian transition (Kalman-style)     median rank  52.0   top-10 hit 14.8%
   bigram table (memorized, 120x120 counts)      median rank  19.0   top-10 hit 35.9%

space from training text only; 1512 held-out steps; tuned beta=0.0005, h=30, mix=0.5
  frequency only                                       median rank  39.0  top-10 20.1%  6.748 bits/word
  Gaussian around current word (full distances)        median rank  34.0  top-10 24.7%  6.742 bits/word
  bigram table (memorized)                             median rank  20.0  top-10 34.5%  6.682 bits/word
  bigram + Gaussian-kernel smoothing in Galileo space  median rank  33.0  top-10 24.3%  6.610 bits/word

Mantel test, position-habit difference vs Galileo distance: r = 0.028, null 99th pct 0.056, p = 0.1299
```

