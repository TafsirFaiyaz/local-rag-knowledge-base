# Information Security Policy

## Scope

This policy applies to the Atlas knowledge platform, its supporting
infrastructure, and every employee or contractor who accesses production data.
The security team reviews the policy at least once per calendar year.

## Data protection

All customer documents are encrypted at rest with AES-256. Backups use the same
encryption standard and are stored in a separate geographic region. Data in
transit is protected with TLS 1.3; older protocol versions are disabled at the
load balancer. Encryption keys are rotated every 90 days and are managed by the
platform key service.

## Access control

Production access requires single sign-on with multi-factor authentication.
Permissions follow least privilege: engineers receive read-only access by
default and must request a time-bound break-glass role for write operations.
Break-glass sessions are limited to four hours and generate a high-priority
security alert. Quarterly access reviews remove accounts that no longer need
production privileges.

## Audit logging

Audit logs record authentication events, permission changes, document uploads,
document deletions, and administrative queries. Audit logs are retained for 365
days in write-once storage. Security investigations can place a legal hold on
specific log segments, which prevents deletion until the hold is released by the
general counsel.

## Incident response

A Sev-1 security incident is declared when there is confirmed unauthorized
access to customer data or a sustained outage of the document service. The
on-call security engineer must acknowledge a Sev-1 page within 15 minutes and
open an incident channel within 30 minutes. The incident commander provides
status updates every 60 minutes until containment. A post-incident review is
completed within five business days.

## Vendor management

Subprocessors that handle customer data must complete a security questionnaire
and provide a current SOC 2 Type II report. New subprocessors require approval
from the security team and the data protection officer before onboarding.
