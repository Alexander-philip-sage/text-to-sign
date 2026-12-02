# text-to-sign
building a language translator from english (text) to ASL avatar (video). All served in AWS

## Architecture

1. FastAPI on AWS EC2 (t4g.medium, Docker) takes in english text data
2. T5 model converts it to asl gloss
3. 2D keypoints are looked up for each gloss
4. a video is made by stitching keypoints together
5. a link to the video in S3 is returned.

## Work To Do

1. fine tune a T5 model to map sequence (english text) to sequence (ASL gloss)
2. Run a pose estimator (MediaPipe) over every clip in WLASL to create a mapping between gloss -> 2D keypoints
3. save the list of keypoints for each gloss as a single file. 
4. on inference, convert english to gloss, for each word in gloss, lookup the corresponding pose video, add frames between videos with interpolation so the stick figure's motions are smooth. Add the gloss word to the video.
5. setup the algorithm with FastAPI on AWS EC2
6. Returns JSON keypoints + S3 link to rendered video in public bucket

## Deploy

Needs the AWS CLI v2 (`aws configure`) and Docker. The image is built on the Jetson (arm64) and runs on an EC2 t4g.medium in us-west-2.

```bash
./deploy/deploy.sh deploy    # first time: ECR, IAM role, security group, build + push, launch
./deploy/deploy.sh update    # rebuild + push, restart the container
./deploy/deploy.sh status    # instance state, public IP, /health
./deploy/deploy.sh logs      # container logs
./deploy/deploy.sh destroy   # terminate the instance
```

To limit access to your own IP: `ALLOWED_CIDR=$(curl -s https://checkip.amazonaws.com)/32 ./deploy/deploy.sh deploy`.
Public video links need a bucket policy that allows `s3:GetObject` on `sage-text-to-asl/videos/*`. To keep the bucket private, deploy with `URL_MODE=presigned` instead.

## Using the API

```bash
curl -X POST http://<ip>/translate -H 'Content-Type: application/json' \
  -d '{"text": "My dog is very cute."}'
```

Returns the video's `url` and `s3_uri`, plus the `gloss`, sign `segments`, and any `skipped` words. Optional fields: `gloss` (skip T5), `speed` (0.25–4), `fingerspell` (default true), `include_keypoints` (also upload the keypoints as JSON). `GET /health` is the health check. Interactive docs are at `http://<ip>/docs`.

To render locally without the API: `python text_to_video.py "Hello" -o hello.mp4`

## Sign-Speak Research

[SignSpeak: AI-Powered Real-Time Sign Language Interpretation with Deep Learning and Speech Synthesis](https://ieeexplore.ieee.org/document/11407238)

[Comparing Sign Language AI and Human Interpreters: Evaluating Efficiency for
Greater Social Sustainability](https://www.sign-speak.com/research/Efficency.pdf)
