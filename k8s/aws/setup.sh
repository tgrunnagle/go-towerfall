# Creates the prod stack, or resumes a partial one. Sourced by
# `task aws:cluster-setup` after lib.sh, with GH_REPO and USER_DATA_FILE set,
# and PROD_HOST, INSTANCE_TYPE, BUDGET_EMAIL, and BUDGET_USD from k8s/.env,
# the environment, or the command line.
#
# Each step looks its resource up (by the stack tag, or by its fixed name for
# IAM, SSM, and the budget) and creates it only if it is missing, so a re-run
# after a failure or Ctrl-C picks up where the last one stopped.
set -e

PROD_HOST=${PROD_HOST:-}
INSTANCE_TYPE=${INSTANCE_TYPE:-t4g.small}
BUDGET_EMAIL=${BUDGET_EMAIL:-}
BUDGET_USD=${BUDGET_USD:-25}
if [ -z "$PROD_HOST" ]; then
  echo "PROD_HOST is not set. Set it in k8s/.env (copy k8s/.env.example), or pass PROD_HOST=<host>." >&2
  exit 1
fi
case "$PROD_HOST" in
  *.*) ;;
  *) echo "PROD_HOST must be a DNS name such as game.example.com, got '$PROD_HOST'." >&2; exit 1 ;;
esac
case "$PROD_HOST" in
  *[!a-zA-Z0-9.-]* | .* | *. | -*)
    echo "PROD_HOST must be a DNS name such as game.example.com, got '$PROD_HOST'." >&2; exit 1 ;;
esac
if [ -n "$BUDGET_EMAIL" ]; then
  case "$BUDGET_EMAIL" in
    *@*.*) ;;
    *) echo "BUDGET_EMAIL must be an email address, got '$BUDGET_EMAIL'." >&2; exit 1 ;;
  esac
  # It is spliced into JSON for the budget calls, so allow only plain address characters.
  case "$BUDGET_EMAIL" in
    *[!A-Za-z0-9._%+@-]*)
      echo "BUDGET_EMAIL may contain only letters, digits, and . _ % + @ -, got '$BUDGET_EMAIL'." >&2; exit 1 ;;
  esac
  case "$BUDGET_USD" in
    "" | *[!0-9]*) echo "BUDGET_USD must be a whole number of dollars, got '$BUDGET_USD'." >&2; exit 1 ;;
  esac
fi
if ! gh auth status >/dev/null 2>&1; then
  echo "The GitHub CLI is not logged in. Run 'gh auth login' first; setup creates the '$GH_ENVIRONMENT' environment on $GH_REPO." >&2
  exit 1
fi
aws_init

say_exists() { echo "  exists   $1"; }
say_created() { echo "  created  $1"; }
# first WORDS: print the first whitespace-separated word.
first() {
  set -- $1
  printf '%s' "${1:-}"
}

echo "Setting up the prod stack in account $ACCOUNT_ID, region $AWS_REGION"

# The AMI follows the instance type's architecture (arm64 for the default t4g.small).
arch=$(aws_text ec2 describe-instance-types --instance-types "$INSTANCE_TYPE" \
  --query 'InstanceTypes[0].ProcessorInfo.SupportedArchitectures[0]')
case "$arch" in
  arm64 | x86_64) ami_param=/aws/service/ami-amazon-linux-latest/al2023-ami-kernel-default-$arch ;;
  *) echo "Unsupported architecture '$arch' for instance type $INSTANCE_TYPE." >&2; exit 1 ;;
esac

#
# Network: a VPC with one public subnet, an internet gateway, and a route table.
#
vpc=$(first "$(find_vpcs)")
if [ -z "$vpc" ]; then
  vpc=$(aws_text ec2 create-vpc --cidr-block 10.40.0.0/16 \
    --tag-specifications "ResourceType=vpc,Tags=[$STACK_TAGS,{Key=Name,Value=$NAME_PREFIX}]" \
    --query Vpc.VpcId)
  aws ec2 wait vpc-available --vpc-ids "$vpc"
  say_created "VPC $vpc"
else
  say_exists "VPC $vpc"
fi

igw=$(first "$(aws_text ec2 describe-internet-gateways --filters "$STACK_FILTER" \
  --query 'InternetGateways[].InternetGatewayId')")
if [ -z "$igw" ]; then
  igw=$(aws_text ec2 create-internet-gateway \
    --tag-specifications "ResourceType=internet-gateway,Tags=[$STACK_TAGS,{Key=Name,Value=$NAME_PREFIX}]" \
    --query InternetGateway.InternetGatewayId)
  say_created "internet gateway $igw"
else
  say_exists "internet gateway $igw"
fi
igw_vpc=$(aws_text ec2 describe-internet-gateways --internet-gateway-ids "$igw" \
  --query 'InternetGateways[0].Attachments[0].VpcId')
if [ "$igw_vpc" != "$vpc" ]; then
  aws ec2 attach-internet-gateway --internet-gateway-id "$igw" --vpc-id "$vpc"
  say_created "internet gateway attachment to $vpc"
fi

subnet=$(first "$(aws_text ec2 describe-subnets --filters "$STACK_FILTER" Name=vpc-id,Values="$vpc" \
  --query 'Subnets[].SubnetId')")
if [ -z "$subnet" ]; then
  # An availability zone that offers the instance type.
  az=$(first "$(aws_text ec2 describe-instance-type-offerings --location-type availability-zone \
    --filters Name=instance-type,Values="$INSTANCE_TYPE" --query 'InstanceTypeOfferings[].Location')")
  if [ -z "$az" ]; then
    echo "No availability zone in $AWS_REGION offers $INSTANCE_TYPE." >&2
    exit 1
  fi
  subnet=$(aws_text ec2 create-subnet --vpc-id "$vpc" --cidr-block 10.40.0.0/24 --availability-zone "$az" \
    --tag-specifications "ResourceType=subnet,Tags=[$STACK_TAGS,{Key=Name,Value=$NAME_PREFIX}]" \
    --query Subnet.SubnetId)
  say_created "subnet $subnet ($az)"
else
  say_exists "subnet $subnet"
fi

rt=$(first "$(aws_text ec2 describe-route-tables --filters "$STACK_FILTER" Name=vpc-id,Values="$vpc" \
  --query 'RouteTables[].RouteTableId')")
if [ -z "$rt" ]; then
  rt=$(aws_text ec2 create-route-table --vpc-id "$vpc" \
    --tag-specifications "ResourceType=route-table,Tags=[$STACK_TAGS,{Key=Name,Value=$NAME_PREFIX}]" \
    --query RouteTable.RouteTableId)
  say_created "route table $rt"
else
  say_exists "route table $rt"
fi
default_route=$(aws_text ec2 describe-route-tables --route-table-ids "$rt" \
  --query "RouteTables[0].Routes[?DestinationCidrBlock=='0.0.0.0/0'].GatewayId")
if [ -z "$default_route" ]; then
  aws ec2 create-route --route-table-id "$rt" --destination-cidr-block 0.0.0.0/0 --gateway-id "$igw" >/dev/null
  say_created "default route via $igw"
fi
rt_assoc=$(aws_text ec2 describe-route-tables --route-table-ids "$rt" \
  --query "RouteTables[0].Associations[?SubnetId=='$subnet'].RouteTableAssociationId")
if [ -z "$rt_assoc" ]; then
  aws ec2 associate-route-table --route-table-id "$rt" --subnet-id "$subnet" >/dev/null
  say_created "route table association with $subnet"
fi

#
# Security group: inbound TCP 80 and 443 from anywhere, and nothing else.
#
sg=$(first "$(aws_text ec2 describe-security-groups --filters "$STACK_FILTER" Name=vpc-id,Values="$vpc" \
  --query 'SecurityGroups[].GroupId')")
if [ -z "$sg" ]; then
  sg=$(aws_text ec2 create-security-group --vpc-id "$vpc" --group-name "$NAME_PREFIX-node" \
    --description "towerfall prod node: inbound HTTP and HTTPS only" \
    --tag-specifications "ResourceType=security-group,Tags=[$STACK_TAGS,{Key=Name,Value=$NAME_PREFIX-node}]" \
    --query GroupId)
  say_created "security group $sg"
else
  say_exists "security group $sg"
fi
for port in 80 443; do
  rule=$(aws_text ec2 describe-security-group-rules --filters Name=group-id,Values="$sg" \
    --query "SecurityGroupRules[?!IsEgress && IpProtocol=='tcp' && FromPort==\`$port\` && ToPort==\`$port\` && CidrIpv4=='0.0.0.0/0'].SecurityGroupRuleId")
  if [ -z "$rule" ]; then
    aws ec2 authorize-security-group-ingress --group-id "$sg" \
      --ip-permissions "IpProtocol=tcp,FromPort=$port,ToPort=$port,IpRanges=[{CidrIp=0.0.0.0/0}]" >/dev/null
    say_created "inbound rule TCP $port"
  else
    say_exists "inbound rule TCP $port"
  fi
done

#
# Node role and instance profile: SSM management, plus writing the kubeconfig parameter.
#
param_arn="arn:aws:ssm:$AWS_REGION:$ACCOUNT_ID:parameter$KUBECONFIG_PARAM"
if aws iam get-role --role-name "$NODE_ROLE" >/dev/null 2>&1; then
  say_exists "role $NODE_ROLE"
else
  aws iam create-role --role-name "$NODE_ROLE" --tags "Key=$STACK_TAG_KEY,Value=$STACK_TAG_VALUE" \
    --description "towerfall prod node" \
    --assume-role-policy-document '{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Principal":{"Service":"ec2.amazonaws.com"},"Action":"sts:AssumeRole"}]}' \
    >/dev/null
  say_created "role $NODE_ROLE"
fi
aws iam attach-role-policy --role-name "$NODE_ROLE" \
  --policy-arn arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore
aws iam put-role-policy --role-name "$NODE_ROLE" --policy-name publish-kubeconfig \
  --policy-document '{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Action":"ssm:PutParameter","Resource":"'"$param_arn"'"}]}'

if aws iam get-instance-profile --instance-profile-name "$NODE_PROFILE" >/dev/null 2>&1; then
  say_exists "instance profile $NODE_PROFILE"
else
  aws iam create-instance-profile --instance-profile-name "$NODE_PROFILE" \
    --tags "Key=$STACK_TAG_KEY,Value=$STACK_TAG_VALUE" >/dev/null
  say_created "instance profile $NODE_PROFILE"
fi
profile_roles=$(aws_text iam get-instance-profile --instance-profile-name "$NODE_PROFILE" \
  --query 'InstanceProfile.Roles[].RoleName')
if [ "$profile_roles" != "$NODE_ROLE" ]; then
  aws iam add-role-to-instance-profile --instance-profile-name "$NODE_PROFILE" --role-name "$NODE_ROLE"
  say_created "role $NODE_ROLE in instance profile $NODE_PROFILE"
fi

#
# Deploy access: GitHub's OIDC provider and the role the prod environment assumes.
#
oidc_arn="arn:aws:iam::$ACCOUNT_ID:oidc-provider/$OIDC_HOST"
if aws iam get-open-id-connect-provider --open-id-connect-provider-arn "$oidc_arn" >/dev/null 2>&1; then
  say_exists "OIDC provider $OIDC_HOST (account-wide, reused)"
  has_sts=""
  for client in $(aws_text iam get-open-id-connect-provider --open-id-connect-provider-arn "$oidc_arn" \
    --query 'ClientIDList'); do
    if [ "$client" = "sts.amazonaws.com" ]; then has_sts=1; fi
  done
  if [ -z "$has_sts" ]; then
    aws iam add-client-id-to-open-id-connect-provider --open-id-connect-provider-arn "$oidc_arn" \
      --client-id sts.amazonaws.com
    say_created "client ID sts.amazonaws.com on the OIDC provider"
  fi
else
  # AWS validates GitHub's tokens against its trusted CAs; the thumbprints are
  # GitHub's published ones, for CLI versions that still require the list.
  aws iam create-open-id-connect-provider --url "https://$OIDC_HOST" --client-id-list sts.amazonaws.com \
    --thumbprint-list 6938fd4d98bab03faadb97b34396831e3780aea1 1c58a3a8518e8759bf075b76b750d4f2df264fcd \
    >/dev/null
  say_created "OIDC provider $OIDC_HOST"
fi

deploy_trust='{
  "Version": "2012-10-17",
  "Statement": [{
    "Effect": "Allow",
    "Principal": {"Federated": "'"$oidc_arn"'"},
    "Action": "sts:AssumeRoleWithWebIdentity",
    "Condition": {"StringEquals": {
      "'"$OIDC_HOST"':aud": "sts.amazonaws.com",
      "'"$OIDC_HOST"':sub": "repo:'"$GH_REPO"':environment:'"$GH_ENVIRONMENT"'"
    }}
  }]
}'
if aws iam get-role --role-name "$DEPLOY_ROLE" >/dev/null 2>&1; then
  aws iam update-assume-role-policy --role-name "$DEPLOY_ROLE" --policy-document "$deploy_trust"
  say_exists "role $DEPLOY_ROLE"
else
  aws iam create-role --role-name "$DEPLOY_ROLE" --tags "Key=$STACK_TAG_KEY,Value=$STACK_TAG_VALUE" \
    --description "towerfall prod deploys from the $GH_REPO $GH_ENVIRONMENT environment" \
    --assume-role-policy-document "$deploy_trust" >/dev/null
  say_created "role $DEPLOY_ROLE"
fi
# Sessions only through the port-forwarding document (SessionDocumentAccessCheck
# makes a start-session without a document check the shell document, which is
# not allowed here), only to instances tagged as the prod stack, so the policy
# stays valid when the node is recreated. The document takes any portNumber, so
# the role can forward to any port on the node, not only 6443; it can read the
# cluster-admin kubeconfig anyway (see k8s/AWS.md).
statement_find='{"Sid": "FindNode", "Effect": "Allow", "Action": "ec2:DescribeInstances", "Resource": "*"}'
statement_tunnel='{
  "Sid": "TunnelToProdNode",
  "Effect": "Allow",
  "Action": "ssm:StartSession",
  "Resource": "arn:aws:ec2:'"$AWS_REGION:$ACCOUNT_ID"':instance/*",
  "Condition": {
    "StringEquals": {"aws:ResourceTag/'"$STACK_TAG_KEY"'": "'"$STACK_TAG_VALUE"'"},
    "BoolIfExists": {"ssm:SessionDocumentAccessCheck": "true"}
  }
}'
statement_document='{
  "Sid": "PortForwardingDocumentOnly",
  "Effect": "Allow",
  "Action": "ssm:StartSession",
  "Resource": "arn:aws:ssm:'"$AWS_REGION"'::document/AWS-StartPortForwardingSession",
  "Condition": {"BoolIfExists": {"ssm:SessionDocumentAccessCheck": "true"}}
}'
statement_terminate='{
  "Sid": "EndOwnSessions",
  "Effect": "Allow",
  "Action": "ssm:TerminateSession",
  "Resource": "arn:aws:ssm:*:'"$ACCOUNT_ID"':session/*",
  "Condition": {"StringLike": {"ssm:resourceTag/aws:ssmmessages:session-id": ["${aws:userid}"]}}
}'
statement_kubeconfig='{"Sid": "ReadKubeconfig", "Effect": "Allow", "Action": "ssm:GetParameter", "Resource": "'"$param_arn"'"}'
deploy_policy='{"Version": "2012-10-17", "Statement": [
'"$statement_find,
$statement_tunnel,
$statement_document,
$statement_terminate,
$statement_kubeconfig"'
]}'
aws iam put-role-policy --role-name "$DEPLOY_ROLE" --policy-name deploy --policy-document "$deploy_policy"
deploy_role_arn=$(aws_text iam get-role --role-name "$DEPLOY_ROLE" --query Role.Arn)

#
# The node, and its Elastic IP.
#
node=$(node_instance)
if [ -z "$node" ]; then
  # A kubeconfig parameter left by an earlier node would end the final wait
  # before the new node publishes its own, so remove it first.
  if aws ssm delete-parameter --name "$KUBECONFIG_PARAM" >/dev/null 2>&1; then
    echo "  removed  $KUBECONFIG_PARAM (from an earlier node)"
  fi
  # A new instance profile takes a few seconds to become usable by EC2, so
  # launch retries while EC2 rejects the profile, and fails on anything else.
  tries=0
  while :; do
    if launch_out=$(aws_text ec2 run-instances \
      --image-id "resolve:ssm:$ami_param" \
      --instance-type "$INSTANCE_TYPE" \
      --iam-instance-profile "Name=$NODE_PROFILE" \
      --network-interfaces "DeviceIndex=0,SubnetId=$subnet,Groups=$sg,AssociatePublicIpAddress=true" \
      --metadata-options HttpTokens=required,HttpPutResponseHopLimit=1,HttpEndpoint=enabled \
      --block-device-mappings 'DeviceName=/dev/xvda,Ebs={VolumeSize=20,VolumeType=gp3,Encrypted=true,DeleteOnTermination=true}' \
      --enable-api-termination \
      --user-data "file://$USER_DATA_FILE" \
      --tag-specifications \
        "ResourceType=instance,Tags=[$STACK_TAGS,{Key=Name,Value=$NAME_PREFIX-node}]" \
        "ResourceType=volume,Tags=[$STACK_TAGS,{Key=Name,Value=$NAME_PREFIX-node}]" \
      --query 'Instances[0].InstanceId' 2>&1); then
      # The ID is the last word; anything before it is a CLI warning.
      node=${launch_out##*[[:space:]]}
      break
    fi
    tries=$((tries + 1))
    case "$launch_out" in
      *[Ii]nstance[\ ][Pp]rofile* | *iamInstanceProfile*)
        if [ $tries -lt 12 ]; then
          echo "  EC2 does not see the new instance profile yet; retrying in 10s"
          pause 10
          continue
        fi ;;
    esac
    echo "$launch_out" >&2
    echo "Could not launch the node." >&2
    exit 1
  done
  say_created "node $node ($INSTANCE_TYPE)"
else
  say_exists "node $node"
  state=$(aws_text ec2 describe-instances --instance-ids "$node" --query 'Reservations[0].Instances[0].State.Name')
  if [ "$state" = "stopping" ]; then
    aws ec2 wait instance-stopped --instance-ids "$node"
    state=stopped
  fi
  if [ "$state" = "stopped" ]; then
    aws ec2 start-instances --instance-ids "$node" >/dev/null
    echo "  started  node $node (it was stopped)"
  fi
fi
echo "Waiting for $node to be running..."
aws ec2 wait instance-running --instance-ids "$node"

alloc=$(first "$(find_addresses)")
if [ -z "$alloc" ]; then
  alloc=$(aws_text ec2 allocate-address --domain vpc \
    --tag-specifications "ResourceType=elastic-ip,Tags=[$STACK_TAGS,{Key=Name,Value=$NAME_PREFIX}]" \
    --query AllocationId)
  say_created "Elastic IP $alloc"
else
  say_exists "Elastic IP $alloc"
fi
eip_instance=$(aws_text ec2 describe-addresses --allocation-ids "$alloc" --query 'Addresses[0].InstanceId')
if [ "$eip_instance" != "$node" ]; then
  aws ec2 associate-address --allocation-id "$alloc" --instance-id "$node" --allow-reassociation >/dev/null
  say_created "Elastic IP association with $node"
fi
eip=$(aws_text ec2 describe-addresses --allocation-ids "$alloc" --query 'Addresses[0].PublicIp')

#
# GitHub: the prod environment, deployable from main only, and its secrets and
# variable. The role ARN (it holds the account ID) and the host are secrets, not
# variables, because GitHub masks secrets in the public deploy.yml log, step
# headers included, and prints variables in plain text.
#
gh api -X PUT "repos/$GH_REPO/environments/$GH_ENVIRONMENT" \
  -F 'deployment_branch_policy[protected_branches]=false' \
  -F 'deployment_branch_policy[custom_branch_policies]=true' >/dev/null
has_main=""
for policy in $(gh api "repos/$GH_REPO/environments/$GH_ENVIRONMENT/deployment-branch-policies" \
  --jq '.branch_policies[] | "\(.id)|\(.type // "branch")|\(.name)"'); do
  policy=${policy//$CR/}
  policy_id=${policy%%|*}
  policy_rule=${policy#*|}
  if [ "$policy_rule" = "branch|main" ]; then
    has_main=1
  else
    gh api -X DELETE "repos/$GH_REPO/environments/$GH_ENVIRONMENT/deployment-branch-policies/$policy_id"
    echo "  removed  deployment policy for ${policy_rule%%|*} ${policy_rule#*|} from the $GH_ENVIRONMENT environment"
  fi
done
if [ -z "$has_main" ]; then
  gh api -X POST "repos/$GH_REPO/environments/$GH_ENVIRONMENT/deployment-branch-policies" \
    -f name=main -f type=branch >/dev/null
fi
# The values go on stdin, not --body, so they never appear in the process list.
printf '%s' "$deploy_role_arn" | gh secret set AWS_ROLE_ARN --repo "$GH_REPO" --env "$GH_ENVIRONMENT"
printf '%s' "$PROD_HOST" | gh secret set PROD_HOST --repo "$GH_REPO" --env "$GH_ENVIRONMENT"
gh variable set AWS_REGION --repo "$GH_REPO" --env "$GH_ENVIRONMENT" --body "$AWS_REGION"
# Earlier setups stored these two as variables; remove those copies.
for name in AWS_ROLE_ARN PROD_HOST; do
  gh variable delete "$name" --repo "$GH_REPO" --env "$GH_ENVIRONMENT" >/dev/null 2>&1 || true
done
echo "  set      GitHub environment $GH_ENVIRONMENT on $GH_REPO (branch main only; secrets AWS_ROLE_ARN and PROD_HOST, variable AWS_REGION)"

#
# Optional monthly budget: email at 80% of actual spend and 100% of forecast.
#
if [ -n "$BUDGET_EMAIL" ]; then
  budget='{"BudgetName":"'"$BUDGET_NAME"'","BudgetLimit":{"Amount":"'"$BUDGET_USD"'","Unit":"USD"},"TimeUnit":"MONTHLY","BudgetType":"COST"}'
  if aws budgets describe-budget --account-id "$ACCOUNT_ID" --budget-name "$BUDGET_NAME" >/dev/null 2>&1; then
    aws budgets update-budget --account-id "$ACCOUNT_ID" --new-budget "$budget"
    say_exists "budget $BUDGET_NAME (limit set to $BUDGET_USD USD)"
    # Point both alerts at BUDGET_EMAIL, replacing any other address. The new
    # address goes on before the old ones come off: removing a notification's
    # last subscriber deletes the notification.
    for notification in \
      NotificationType=ACTUAL,ComparisonOperator=GREATER_THAN,Threshold=80,ThresholdType=PERCENTAGE \
      NotificationType=FORECASTED,ComparisonOperator=GREATER_THAN,Threshold=100,ThresholdType=PERCENTAGE; do
      notification_type=${notification%%,*}
      notification_type=${notification_type#NotificationType=}
      if [ -z "$(aws_text budgets describe-notifications-for-budget --account-id "$ACCOUNT_ID" \
        --budget-name "$BUDGET_NAME" \
        --query "Notifications[?NotificationType=='$notification_type'].NotificationType")" ]; then
        aws budgets create-notification --account-id "$ACCOUNT_ID" --budget-name "$BUDGET_NAME" \
          --notification "$notification" --subscribers "SubscriptionType=EMAIL,Address=$BUDGET_EMAIL"
        say_created "budget alert to $BUDGET_EMAIL ($notification_type)"
        continue
      fi
      addresses=$(aws_text budgets describe-subscribers-for-notification --account-id "$ACCOUNT_ID" \
        --budget-name "$BUDGET_NAME" --notification "$notification" \
        --query "Subscribers[?SubscriptionType=='EMAIL'].Address")
      has_email=""
      for address in $addresses; do
        if [ "$address" = "$BUDGET_EMAIL" ]; then has_email=1; fi
      done
      if [ -z "$has_email" ]; then
        aws budgets create-subscriber --account-id "$ACCOUNT_ID" --budget-name "$BUDGET_NAME" \
          --notification "$notification" --subscriber "SubscriptionType=EMAIL,Address=$BUDGET_EMAIL"
        say_created "budget alert to $BUDGET_EMAIL ($notification_type)"
      fi
      for address in $addresses; do
        if [ "$address" != "$BUDGET_EMAIL" ]; then
          aws budgets delete-subscriber --account-id "$ACCOUNT_ID" --budget-name "$BUDGET_NAME" \
            --notification "$notification" --subscriber "SubscriptionType=EMAIL,Address=$address"
          echo "  removed  budget alert to $address ($notification_type)"
        fi
      done
    done
  else
    subscriber='[{"SubscriptionType":"EMAIL","Address":"'"$BUDGET_EMAIL"'"}]'
    notifications='[
      {
        "Notification": {"NotificationType": "ACTUAL", "ComparisonOperator": "GREATER_THAN",
          "Threshold": 80, "ThresholdType": "PERCENTAGE"},
        "Subscribers": '"$subscriber"'
      },
      {
        "Notification": {"NotificationType": "FORECASTED", "ComparisonOperator": "GREATER_THAN",
          "Threshold": 100, "ThresholdType": "PERCENTAGE"},
        "Subscribers": '"$subscriber"'
      }
    ]'
    aws budgets create-budget --account-id "$ACCOUNT_ID" --budget "$budget" \
      --notifications-with-subscribers "$notifications"
    say_created "budget $BUDGET_NAME ($BUDGET_USD USD a month, alerts to $BUDGET_EMAIL)"
  fi
fi

#
# Wait for the node to register with SSM and publish its kubeconfig.
#
echo "Waiting for $node to register with SSM..."
waited=0
while [ "$(aws_text ssm describe-instance-information --filters "Key=InstanceIds,Values=$node" \
  --query 'InstanceInformationList[0].PingStatus')" != "Online" ]; do
  if [ $waited -ge 900 ]; then
    echo "The node did not register with SSM within 15 minutes. Check 'task aws:status' and the instance's system log." >&2
    exit 1
  fi
  pause 10
  waited=$((waited + 10))
done
echo "Waiting for k3s to publish its kubeconfig to $KUBECONFIG_PARAM..."
waited=0
while [ -z "$(aws_text ssm get-parameter --name "$KUBECONFIG_PARAM" --query Parameter.Version 2>/dev/null || true)" ]; do
  if [ $waited -ge 900 ]; then
    echo "k3s did not publish its kubeconfig within 15 minutes. See 'task aws:logs'." >&2
    echo "The node's user data runs only on first boot, so re-running setup does not retry a failed k3s install." >&2
    echo "If the log shows it failed, delete the node (terminate it, or 'task aws:cluster-destroy CONFIRM=prod') and run setup again." >&2
    exit 1
  fi
  pause 10
  waited=$((waited + 10))
done

echo ""
echo "Prod stack ready in $AWS_REGION."
echo "  Node:        $node ($INSTANCE_TYPE)"
echo "  Elastic IP:  $eip"
echo ""
echo "Create this DNS record at your DNS provider:"
echo "  $PROD_HOST.  A  $eip"
echo ""
echo "Then 'task aws:connect' opens a tunnel to the cluster."
