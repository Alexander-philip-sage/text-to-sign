#!/usr/bin/env bash
# Deploy the text-to-sign API to a single EC2 t4g.medium (arm64) running Docker.
#
#   deploy/deploy.sh deploy    first-time setup: ECR repo, IAM role, security group,
#                              build + push image, launch instance, wait for /health
#   deploy/deploy.sh update    rebuild + push image, restart the container on the instance
#   deploy/deploy.sh status    instance state, URL and /health
#   deploy/deploy.sh logs      last 100 lines of container logs
#   deploy/deploy.sh destroy   terminate the instance (keeps ECR repo, role, SG, bucket)
#
# Requirements on this machine: aws CLI v2 with credentials (aws configure), docker, curl, jq.
# The image is built natively here: the Jetson and t4g (Graviton) are both arm64.
#
# Everything is idempotent: re-running `deploy` reuses whatever already exists.
# Override any setting below with an environment variable, e.g.
#   ALLOWED_CIDR=203.0.113.7/32 deploy/deploy.sh deploy
set -euo pipefail

APP="${APP:-text-to-sign}"
REGION="${AWS_REGION:-us-west-2}"
BUCKET="${S3_BUCKET:-sage-text-to-asl}"
INSTANCE_TYPE="${INSTANCE_TYPE:-t4g.medium}"
VOLUME_GB="${VOLUME_GB:-30}"
HTTP_PORT="${HTTP_PORT:-80}"            # public port; the container listens on 8000
ALLOWED_CIDR="${ALLOWED_CIDR:-0.0.0.0/0}"
URL_MODE="${URL_MODE:-public}"          # "public" needs a bucket policy allowing public reads
KEY_NAME="${KEY_NAME:-}"                # optional EC2 key pair for SSH; SSM works without it
TAG="${TAG:-latest}"

ROLE="$APP-ec2-role"
PROFILE="$APP-ec2-profile"
SG_NAME="$APP-sg"
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"

export AWS_DEFAULT_REGION="$REGION" AWS_PAGER=""
log() { printf '\033[1;34m==>\033[0m %s\n' "$*"; }
die() { printf '\033[1;31merror:\033[0m %s\n' "$*" >&2; exit 1; }

usage() { echo "usage: $0 {deploy|update|status|logs|destroy}"; echo; sed -n '2,16p' "$0" | sed 's/^# \{0,1\}//'; exit 1; }
case "${1:-}" in deploy|update|status|logs|destroy) ;; *) usage ;; esac

for cmd in aws docker curl jq; do
  command -v "$cmd" >/dev/null || die "$cmd not found (aws CLI: https://docs.aws.amazon.com/cli/latest/userguide/getting-started-install.html)"
done

ACCOUNT="$(aws sts get-caller-identity --query Account --output text)" || die "aws credentials not configured (run: aws configure)"
REGISTRY="$ACCOUNT.dkr.ecr.$REGION.amazonaws.com"
IMAGE="$REGISTRY/$APP:$TAG"

# --------------------------------------------------------------------------- #
instance_id() {
  aws ec2 describe-instances \
    --filters "Name=tag:Name,Values=$APP" "Name=instance-state-name,Values=pending,running,stopping,stopped" \
    --query 'Reservations[].Instances[].InstanceId' --output text | awk '{print $1}'
}

public_ip() {
  aws ec2 describe-instances --instance-ids "$1" \
    --query 'Reservations[0].Instances[0].PublicIpAddress' --output text
}

ensure_bucket() {
  aws s3api head-bucket --bucket "$BUCKET" 2>/dev/null \
    || die "bucket s3://$BUCKET not found or not accessible in this account"
}

ensure_ecr() {
  if ! aws ecr describe-repositories --repository-names "$APP" >/dev/null 2>&1; then
    log "creating ECR repository $APP"
    aws ecr create-repository --repository-name "$APP" \
      --image-scanning-configuration scanOnPush=true >/dev/null
  fi
}

build_push() {
  for p in t5/models/t5-aslg/model.safetensors data/poses/catalog.json; do
    [[ -e "$REPO_ROOT/$p" ]] || die "missing $p (needed in the image)"
  done
  local unreadable
  unreadable="$(find "$REPO_ROOT/t5/models/t5-aslg" "$REPO_ROOT/data/poses" ! -readable -print -quit)"
  [[ -z "$unreadable" ]] || die "$unreadable is not readable by $(whoami) (saved as root from the container?);
       fix with: sudo chown -R $(whoami): $REPO_ROOT/t5/models $REPO_ROOT/data/poses"
  log "building $IMAGE (arm64)"
  [[ "$(uname -m)" == "aarch64" || "$(uname -m)" == "arm64" ]] \
    || die "this machine is not arm64; build with: docker buildx build --platform linux/arm64"
  docker build -t "$APP:$TAG" "$REPO_ROOT"
  docker tag "$APP:$TAG" "$IMAGE"
  log "pushing to ECR"
  aws ecr get-login-password | docker login --username AWS --password-stdin "$REGISTRY" >/dev/null
  docker push "$IMAGE"
}

ensure_role() {
  if ! aws iam get-role --role-name "$ROLE" >/dev/null 2>&1; then
    log "creating IAM role $ROLE"
    aws iam create-role --role-name "$ROLE" --assume-role-policy-document '{
      "Version": "2012-10-17",
      "Statement": [{"Effect": "Allow", "Principal": {"Service": "ec2.amazonaws.com"},
                     "Action": "sts:AssumeRole"}]}' >/dev/null
    aws iam attach-role-policy --role-name "$ROLE" \
      --policy-arn arn:aws:iam::aws:policy/AmazonEC2ContainerRegistryReadOnly
    aws iam attach-role-policy --role-name "$ROLE" \
      --policy-arn arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore
  fi
  # S3 access for the API: upload videos and sign download URLs (re-applied every run)
  aws iam put-role-policy --role-name "$ROLE" --policy-name "$APP-s3" --policy-document "{
    \"Version\": \"2012-10-17\",
    \"Statement\": [{\"Effect\": \"Allow\", \"Action\": [\"s3:PutObject\", \"s3:GetObject\"],
                     \"Resource\": \"arn:aws:s3:::$BUCKET/*\"}]}"
  if ! aws iam get-instance-profile --instance-profile-name "$PROFILE" >/dev/null 2>&1; then
    aws iam create-instance-profile --instance-profile-name "$PROFILE" >/dev/null
    aws iam add-role-to-instance-profile --instance-profile-name "$PROFILE" --role-name "$ROLE"
    log "waiting for the new instance profile to propagate"
    sleep 15
  fi
}

ensure_sg() {
  local vpc sg
  vpc="$(aws ec2 describe-vpcs --filters Name=isDefault,Values=true --query 'Vpcs[0].VpcId' --output text)"
  [[ "$vpc" != "None" ]] || die "no default VPC in $REGION; set up a VPC/subnet and adapt this script"
  sg="$(aws ec2 describe-security-groups --filters "Name=group-name,Values=$SG_NAME" "Name=vpc-id,Values=$vpc" \
        --query 'SecurityGroups[0].GroupId' --output text)"
  if [[ "$sg" == "None" ]]; then
    log "creating security group $SG_NAME (port $HTTP_PORT from $ALLOWED_CIDR)" >&2
    sg="$(aws ec2 create-security-group --group-name "$SG_NAME" --vpc-id "$vpc" \
          --description "$APP API" --query GroupId --output text)"
    aws ec2 authorize-security-group-ingress --group-id "$sg" \
      --protocol tcp --port "$HTTP_PORT" --cidr "$ALLOWED_CIDR" >/dev/null
    if [[ -n "$KEY_NAME" ]]; then
      aws ec2 authorize-security-group-ingress --group-id "$sg" \
        --protocol tcp --port 22 --cidr "$ALLOWED_CIDR" >/dev/null
    fi
  fi
  echo "$sg"
}

user_data() {
  # Runs once as root on first boot (Amazon Linux 2023 ships the aws CLI and SSM agent).
  cat <<EOF
#!/bin/bash
set -euxo pipefail
dnf install -y docker
systemctl enable --now docker

cat > /usr/local/bin/$APP-update <<'SCRIPT'
#!/bin/bash
# Pull the latest image and (re)start the API container.
set -euo pipefail
aws ecr get-login-password --region $REGION | docker login --username AWS --password-stdin $REGISTRY
docker pull $IMAGE
docker rm -f $APP 2>/dev/null || true
docker run -d --name $APP --restart unless-stopped -p $HTTP_PORT:8000 \\
  -e AWS_REGION=$REGION -e S3_BUCKET=$BUCKET -e URL_MODE=$URL_MODE \\
  --log-opt max-size=50m --log-opt max-file=3 \\
  $IMAGE
docker image prune -f
SCRIPT
chmod +x /usr/local/bin/$APP-update
/usr/local/bin/$APP-update
EOF
}

launch() {
  local sg ami id key_args=()
  sg="$(ensure_sg)"
  ami="$(aws ssm get-parameter --name /aws/service/ami-amazon-linux-latest/al2023-ami-kernel-default-arm64 \
         --query Parameter.Value --output text)"
  [[ -n "$KEY_NAME" ]] && key_args=(--key-name "$KEY_NAME")
  log "launching $INSTANCE_TYPE ($ami)" >&2
  id="$(aws ec2 run-instances \
        --image-id "$ami" --instance-type "$INSTANCE_TYPE" "${key_args[@]}" \
        --iam-instance-profile "Name=$PROFILE" \
        --security-group-ids "$sg" \
        --associate-public-ip-address \
        --metadata-options HttpTokens=required,HttpPutResponseHopLimit=2 \
        --block-device-mappings "[{\"DeviceName\":\"/dev/xvda\",\"Ebs\":{\"VolumeSize\":$VOLUME_GB,\"VolumeType\":\"gp3\"}}]" \
        --user-data "$(user_data)" \
        --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=$APP}]" \
        --query 'Instances[0].InstanceId' --output text)"
  aws ec2 wait instance-running --instance-ids "$id"
  echo "$id"
}

wait_healthy() {
  local url="http://$1:$HTTP_PORT/health"
  log "waiting for $url (first boot pulls a ~3 GB image and loads the model; allow ~5 min)"
  for _ in $(seq 1 60); do
    if curl -fsS --max-time 5 "$url" 2>/dev/null; then echo; return 0; fi
    sleep 10
  done
  die "API did not become healthy; check with: $0 logs"
}

ssm_run() {  # run a shell command on the instance via SSM and print its output
  local id="$1" cmd="$2" cid status
  cid="$(aws ssm send-command --instance-ids "$id" --document-name AWS-RunShellScript \
         --parameters "$(jq -cn --arg c "$cmd" '{commands: [$c]}')" \
         --query Command.CommandId --output text)"
  for _ in $(seq 1 90); do
    sleep 4
    status="$(aws ssm get-command-invocation --command-id "$cid" --instance-id "$id" \
              --query Status --output text 2>/dev/null || echo Pending)"
    [[ "$status" == Pending || "$status" == InProgress || "$status" == Delayed ]] || break
  done
  aws ssm get-command-invocation --command-id "$cid" --instance-id "$id" \
    --query '[StandardOutputContent, StandardErrorContent]' --output text
  [[ "$status" == Success ]] || die "remote command finished with status $status"
}

# --------------------------------------------------------------------------- #
cmd_deploy() {
  ensure_bucket
  ensure_ecr
  build_push
  ensure_role
  local id ip
  id="$(instance_id)"
  if [[ -n "$id" ]]; then
    log "instance $id already exists; updating it instead"
    aws ec2 start-instances --instance-ids "$id" >/dev/null
    aws ec2 wait instance-running --instance-ids "$id"
    ssm_run "$id" "/usr/local/bin/$APP-update"
  else
    id="$(launch)"
  fi
  ip="$(public_ip "$id")"
  wait_healthy "$ip"
  log "deployed: instance $id"
  echo "  API:   http://$ip:$HTTP_PORT   (docs at /docs)"
  echo "  try:   curl -X POST http://$ip:$HTTP_PORT/translate -H 'Content-Type: application/json' -d '{\"text\": \"My dog is very cute.\"}'"
}

cmd_update() {
  local id ip
  id="$(instance_id)"; [[ -n "$id" ]] || die "no instance found; run: $0 deploy"
  build_push
  log "restarting container on $id"
  ssm_run "$id" "/usr/local/bin/$APP-update"
  ip="$(public_ip "$id")"
  wait_healthy "$ip"
}

cmd_status() {
  local id ip
  id="$(instance_id)"; [[ -n "$id" ]] || { echo "no instance"; return; }
  aws ec2 describe-instances --instance-ids "$id" \
    --query 'Reservations[0].Instances[0].[InstanceId,InstanceType,State.Name,PublicIpAddress]' --output text
  ip="$(public_ip "$id")"
  [[ "$ip" != "None" ]] && curl -fsS --max-time 5 "http://$ip:$HTTP_PORT/health" && echo || true
}

cmd_logs() {
  local id; id="$(instance_id)"; [[ -n "$id" ]] || die "no instance found"
  ssm_run "$id" "docker logs --tail 100 $APP 2>&1 || tail -50 /var/log/cloud-init-output.log"
}

cmd_destroy() {
  local id; id="$(instance_id)"; [[ -n "$id" ]] || { echo "no instance"; return; }
  read -r -p "Terminate instance $id? [y/N] " ok
  [[ "$ok" == y || "$ok" == Y ]] || exit 0
  aws ec2 terminate-instances --instance-ids "$id" >/dev/null
  aws ec2 wait instance-terminated --instance-ids "$id"
  log "terminated $id (ECR repo, IAM role, security group and bucket were kept)"
}

case "${1:-}" in
  deploy)  cmd_deploy ;;
  update)  cmd_update ;;
  status)  cmd_status ;;
  logs)    cmd_logs ;;
  destroy) cmd_destroy ;;
  *) usage ;;
esac
