# text-to-sign
building a language translator from english (text) to ASL avatar (video). All served in AWS

## Architecture


## Work To Do

1. fine tune a T5 model to map sequence (english text) to sequence (ASL gloss)
2. Run a pose estimator (MediaPipe) over every clip in WLASL / MS-ASL to create a mapping between gloss -> 2D keypoints
3. save the list of keypoints for each gloss as a single file. 
4. on inference, convert english to gloss, for each word in gloss, lookup the corresponding pose video, add frames between videos with interpolation so the stick figure's motions are smooth. Add the gloss word to the video.
5. setup the algorithm with FastAPI on AWS ECS
6. Returns JSON keypoints + S3 link to rendered video in public bucket


## Sign-Speak Research

[SignSpeak: AI-Powered Real-Time Sign Language Interpretation with Deep Learning and Speech Synthesis](https://ieeexplore.ieee.org/document/11407238)

[Comparing Sign Language AI and Human Interpreters: Evaluating Efficiency for
Greater Social Sustainability](https://www.sign-speak.com/research/Efficency.pdf)
