# Quarter 2 elevator pitch notes

Each person should practice a verbal pitch of about **2 minutes 30 seconds**. Use the prompts below to speak in your own words. Bring the pitch to the TA dry run, then record and submit your own video as described in the course instructions.

## Shared outline

- **Context, 25 seconds.** Start with someone adjusting an image prompt and waiting for the next result. Explain why generating on a laptop is useful and why several minutes per revision gets in the way.
- **Complication, 30 seconds.** Explain that the model repeatedly cleans up a noisy image. In Quarter 1 we used previous calculations to estimate some of those steps. The resulting images were closer to the full run than simply shortening the run at similar speed. A fixed schedule still asks the model to recompute at the same interval throughout the image.
- **Question, 20 seconds.** Can the generator tell when an estimate is reliable enough to use, and do so cheaply enough to save more time than a well-tuned fixed schedule?
- **Approach and test, 55 seconds.** First find the fastest fixed schedule that meets the quality target. Then test a rule that recalculates sooner when the image is changing quickly. Use the same prompts and starting noise for each method and compare total waiting time, automated image scores, and whether people spot differences in details such as counts or text. Our target is at least 15% less waiting than the tuned fixed schedule while meeting the pre-set quality limits.
- **Output and relevance, 20 seconds.** Close with the report and local demo. The result will show how much faster a laptop can generate an image at the chosen quality level and where the shortcut fails.

## Individual starting points

- **Brian Liu.** Open with iterating on a prompt while someone waits beside you. Focus on the fairness of starting each comparison from the same prompt and noise. Explain why a well-tuned fixed schedule is the benchmark to beat.
- **Alexander Takamoto.** Open with the idea of estimating how an image is changing from the last few updates. Explain when the estimate can be trusted and what happens when it starts to drift.
- **Edward Zhang.** Open with a request for a sign with specific wording or an exact number of objects. Explain how the comparison checks that important details survive the faster generation process.
- **Alan Xia.** Open with wanting fast image previews on an ordinary laptop. Explain that the test counts the time spent checking estimates and measures peak memory alongside waiting time.
