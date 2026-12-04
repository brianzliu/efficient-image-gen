# Quarter 2 elevator pitch notes

Each person should practice a verbal pitch of about **2 minutes 30 seconds**. The rubric asks for 2 to 3 minutes. Use the prompts below to speak in your own words, without slides and without reading a script. Keep implementation details light and focus on the problem, why it matters, and how we will measure success. Bring the pitch to the TA dry run, then record and submit your own video as described in the course instructions.

## Shared outline

- **Context, 25 seconds.** Start with someone adjusting an image prompt and waiting for the next result. Explain why generating on your own laptop is useful: it is private and free per image. Then explain the catch: each try can take about five minutes and use most of the laptop's memory.
- **Complication, 35 seconds.** Explain that the generator cleans up a noisy image over many rounds, each running a large neural network. In Quarter 1 we found three separate costs: how many times the network runs, how much text and image data it processes each time, and how much memory it takes. We found a fix for each one. Predicting some rounds made generation almost three times faster, dropping unused padding after the prompt made each round about 30% faster, and loading the network piece by piece cut memory from about 11 GB to 2 GB. The catch is that we tested each fix alone, and some combinations hurt each other.
- **Question, 20 seconds.** Without retraining the model, how much faster can we make image generation on a Mac, and how much memory can we save, while keeping images looking the same? How much does each fix save by itself, and how much more do we get by combining them?
- **Hypothesis and test, 50 seconds.** Our hypothesis is that combining fixes will be at least 15% faster than the best single fix while keeping images close to the original, and that the best combination will not simply be the best version of each fix stacked together, because the fixes share one quality budget. To test it, we will compare several fixes for each cost on practice prompts, stack the best ones one at a time to see what each adds, and search a few combinations for the fastest one. Then we will test the winners on 30 new prompts they have never seen. We count success with waiting time, memory, automated image scores, and whether people spot mistakes such as a wrong number of objects or misspelled text.
- **Output and relevance, 20 seconds.** Close with the report, the website, and the local demo. People will be able to see which settings fit their laptop's memory and their quality needs, and which fixes work against each other.

## Individual starting points

Each person can open from their own part of the project, then follow the shared outline.

- **Brian Liu (guidance, memory, and checking details).** Open with a request for a sign with exact wording or an exact number of objects. Explain that shrinking the model to fit a laptop can lose detail, and how the evaluation checks that important details survive.
- **Alexander Takamoto (running the network less often).** Open with predicting how an image is changing from the last few rounds instead of recomputing it. Explain how deciding when to recompute, either on a fixed rhythm or when the image changes quickly, affects speed and quality.
- **Edward Zhang (combining the fixes).** Open with the idea that two improvements do not always add up, such as two shortcuts that conflict. Explain why testing every combination on the same prompts is the fair way to compare the best single fix with the best combination.
- **Alan Xia (less work per round, and timing).** Open with the fact that every round processes a long prompt slot that is mostly empty padding. Explain how trimming it saves time, and why we time every method on the same laptop.
