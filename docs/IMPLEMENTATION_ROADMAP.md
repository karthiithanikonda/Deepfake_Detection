# Implementation roadmap

In order. Times are estimates.

| # | Task | Time | Needs |
|---|---|---|---|
| 1 | Upload one real and one fake video in the app on the laptop and look at the results | 10 minutes | you |
| 2 | Upload the code to GitHub with `UPLOAD_TO_GITHUB.bat` | 5 minutes | your GitHub sign-in |
| 3 | Run `pytest` on the laptop | 5 minutes | nothing |
| 4 | Try 20 to 30 of your own phone videos and note the mistakes | 1 to 2 hours | videos you may use |
| 5 | Train the frame model with compressed copies of the clips, then measure both again | about 2 hours of computer time | nothing |
| 6 | Test on a second dataset, for example Celeb-DF or DFDC | 1 to 3 days, plus waiting for access | a dataset request |
| 7 | Build and try the Docker version | 1 hour | Docker Desktop |

Steps 1 to 3 finish the application. Steps 4 to 6 are research work. Step 5 matters most for videos from messaging apps.
