# text-to-sign
building a language translator from english (text) to ASL avatar (video). All served in AWS

If you have 1–2 weeks before your interview, build this exact loop:Input Text $\rightarrow$ Fine-tuned T5 (English to Gloss) $\rightarrow$ Transformer / Lookup + Interpolation (Gloss to 3D Keypoints) $\rightarrow$ FastAPI on AWS ECS $\rightarrow$ Returns JSON keypoints + S3 link to rendered video.

## Sign-Speak Research

[SignSpeak: AI-Powered Real-Time Sign Language Interpretation with Deep Learning and Speech Synthesis](https://ieeexplore.ieee.org/document/11407238)

[Comparing Sign Language AI and Human Interpreters: Evaluating Efficiency for
Greater Social Sustainability](https://www.sign-speak.com/research/Efficency.pdf)
