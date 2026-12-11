# Deletes the prod stack. Sourced by `task aws:cluster-destroy` after lib.sh,
# with CONFIRM and GH_REPO set. Without CONFIRM=prod it only lists what it
# would delete and exits non-zero.
#
# Every step tolerates a resource that is already gone, so destroy works on a
# half-created stack and can be run again.
set -e
if ! gh auth status >/dev/null 2>&1; then
  echo "The GitHub CLI is not logged in. Run 'gh auth login' first; destroy deletes the '$GH_ENVIRONMENT' environment on $GH_REPO." >&2
  exit 1
fi
aws_init

# ids_of DESCRIBE_COMMAND QUERY: IDs of one EC2 resource type with the stack tag.
ids_of() {
  aws_text ec2 "$1" --filters "$STACK_FILTER" --query "$2"
}
# retry COMMAND...: retry for up to three minutes while dependencies drain
# (a terminated instance's network interface, for example).
retry() {
  _tries=0
  until "$@"; do
    _tries=$((_tries + 1))
    if [ $_tries -ge 18 ]; then return 1; fi
    echo "  waiting 10s for dependencies to clear, then retrying: $*" >&2
    pause 10
  done
}
iam_role_exists() { aws iam get-role --role-name "$1" >/dev/null 2>&1; }

instances=$(find_instances)
addresses=$(find_addresses)
sgs=$(ids_of describe-security-groups 'SecurityGroups[].GroupId')
subnets=$(ids_of describe-subnets 'Subnets[].SubnetId')
rts=$(ids_of describe-route-tables 'RouteTables[].RouteTableId')
igws=$(ids_of describe-internet-gateways 'InternetGateways[].InternetGatewayId')
vpcs=$(find_vpcs)
roles=""
for role in "$NODE_ROLE" "$DEPLOY_ROLE"; do
  if iam_role_exists "$role"; then roles="$roles $role"; fi
done
profile=""
if aws iam get-instance-profile --instance-profile-name "$NODE_PROFILE" >/dev/null 2>&1; then profile=$NODE_PROFILE; fi
param=""
if aws ssm get-parameter --name "$KUBECONFIG_PARAM" >/dev/null 2>&1; then param=$KUBECONFIG_PARAM; fi
budget=""
if aws budgets describe-budget --account-id "$ACCOUNT_ID" --budget-name "$BUDGET_NAME" >/dev/null 2>&1; then budget=$BUDGET_NAME; fi
gh_env=""
# Only "not found" means there is no environment; any other failure stops destroy.
if gh_out=$(gh api "repos/$GH_REPO/environments/$GH_ENVIRONMENT" 2>&1); then
  gh_env=$GH_ENVIRONMENT
else
  case "$gh_out" in
    *"HTTP 404"*) ;;
    *) echo "Could not check the '$GH_ENVIRONMENT' environment on $GH_REPO: $gh_out" >&2; exit 1 ;;
  esac
fi

# has_words TEXT: true when TEXT holds anything besides whitespace.
has_words() {
  [ -n "$(printf '%s' $1)" ]
}
# list LABEL ITEMS: one line per resource type that has any.
list() {
  if has_words "$2"; then echo "  $1:$(printf ' %s' $2)"; fi
}

echo "Prod stack in account $ACCOUNT_ID, region $AWS_REGION:"
found="$instances$addresses$sgs$subnets$rts$igws$vpcs$roles$profile$param$budget$gh_env"
if ! has_words "$found"; then
  echo "  nothing found"
else
  list "instances" "$instances"
  list "Elastic IPs" "$addresses"
  list "security groups" "$sgs"
  list "subnets" "$subnets"
  list "route tables" "$rts"
  list "internet gateways" "$igws"
  list "VPCs" "$vpcs"
  list "IAM roles" "$roles"
  list "instance profile" "$profile"
  list "SSM parameter" "$param"
  list "budget" "$budget"
  list "GitHub environment on $GH_REPO" "$gh_env"
fi

if [ "$CONFIRM" != "prod" ]; then
  echo ""
  echo "Nothing deleted. Run 'task aws:cluster-destroy CONFIRM=prod' to delete these."
  exit 1
fi
if ! has_words "$found"; then
  echo "Nothing to delete."
  exit 0
fi

# 1. The node.
if has_words "$instances"; then
  echo "Terminating $instances and waiting..."
  aws ec2 terminate-instances --instance-ids $instances >/dev/null
  aws ec2 wait instance-terminated --instance-ids $instances
fi

# 2. The Elastic IP.
for alloc in $addresses; do
  assoc=$(aws_text ec2 describe-addresses --allocation-ids "$alloc" --query 'Addresses[0].AssociationId')
  if [ -n "$assoc" ]; then aws ec2 disassociate-address --association-id "$assoc"; fi
  aws ec2 release-address --allocation-id "$alloc" >/dev/null
  echo "  released Elastic IP $alloc"
done

# 3. The network.
for sg in $sgs; do
  retry aws ec2 delete-security-group --group-id "$sg" >/dev/null
  echo "  deleted  security group $sg"
done
for subnet in $subnets; do
  retry aws ec2 delete-subnet --subnet-id "$subnet" >/dev/null
  echo "  deleted  subnet $subnet"
done
for rt in $rts; do
  for assoc in $(aws_text ec2 describe-route-tables --route-table-ids "$rt" \
    --query 'RouteTables[0].Associations[?!Main].RouteTableAssociationId'); do
    aws ec2 disassociate-route-table --association-id "$assoc" >/dev/null
  done
  aws ec2 delete-route-table --route-table-id "$rt" >/dev/null
  echo "  deleted  route table $rt"
done
for igw in $igws; do
  for vpc in $(aws_text ec2 describe-internet-gateways --internet-gateway-ids "$igw" \
    --query 'InternetGateways[0].Attachments[].VpcId'); do
    retry aws ec2 detach-internet-gateway --internet-gateway-id "$igw" --vpc-id "$vpc" >/dev/null
  done
  aws ec2 delete-internet-gateway --internet-gateway-id "$igw" >/dev/null
  echo "  deleted  internet gateway $igw"
done
for vpc in $vpcs; do
  retry aws ec2 delete-vpc --vpc-id "$vpc" >/dev/null
  echo "  deleted  VPC $vpc"
done

# 4. IAM, the kubeconfig parameter, and the budget.
if [ -n "$profile" ]; then
  for role in $(aws_text iam get-instance-profile --instance-profile-name "$profile" \
    --query 'InstanceProfile.Roles[].RoleName'); do
    aws iam remove-role-from-instance-profile --instance-profile-name "$profile" --role-name "$role" >/dev/null
  done
  aws iam delete-instance-profile --instance-profile-name "$profile" >/dev/null
  echo "  deleted  instance profile $profile"
fi
for role in $roles; do
  for arn in $(aws_text iam list-attached-role-policies --role-name "$role" --query 'AttachedPolicies[].PolicyArn'); do
    aws iam detach-role-policy --role-name "$role" --policy-arn "$arn" >/dev/null
  done
  for name in $(aws_text iam list-role-policies --role-name "$role" --query 'PolicyNames'); do
    aws iam delete-role-policy --role-name "$role" --policy-name "$name" >/dev/null
  done
  for other in $(aws_text iam list-instance-profiles-for-role --role-name "$role" \
    --query 'InstanceProfiles[].InstanceProfileName'); do
    aws iam remove-role-from-instance-profile --instance-profile-name "$other" --role-name "$role" >/dev/null
  done
  aws iam delete-role --role-name "$role" >/dev/null
  echo "  deleted  role $role"
done
if [ -n "$param" ]; then
  aws ssm delete-parameter --name "$param" >/dev/null
  echo "  deleted  parameter $param"
fi
if [ -n "$budget" ]; then
  aws budgets delete-budget --account-id "$ACCOUNT_ID" --budget-name "$budget" >/dev/null
  echo "  deleted  budget $budget"
fi

# 5. The GitHub environment.
if [ -n "$gh_env" ]; then
  gh api -X DELETE "repos/$GH_REPO/environments/$gh_env"
  echo "  deleted  GitHub environment $gh_env on $GH_REPO"
fi

echo ""
echo "Prod stack deleted."
echo "Kept the IAM OIDC provider for $OIDC_HOST: it is account-wide, and other projects may use it."
echo "Remove the DNS A record for the prod host at your DNS provider."
