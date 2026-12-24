"""Bind cockpit proposals to one verified human approval and one target version."""
from __future__ import annotations

import asyncio
import copy
import os
import time
import uuid

from .cockpit_contract import (
    build_cockpit_error, resolve_cockpit_action_risk, sanitize_spoken_summary,
    validate_cockpit_tool_args,
)
from .cockpit_media import compute_fd_sha256_and_size, validate_media_filepath
from .cockpit_ops import CockpitOperationError, check_lane, is_card_lane
from .guardrails import canonical_args_sha256


def reject(code, message, status=409, **extra):
    raise CockpitOperationError(code, message, status_code=status, **extra)


def resolve_target(args, snapshot, collection, key):
    rows = snapshot['waiting_human' if collection == 'waiting_human' else 'ready_frontier']
    meta = snapshot['collections'][collection]
    ref = args.pop('ref', None)
    if ref and key in args and args[key] != ref:
        reject('AMBIGUOUS_REF', 'Supply one target only.', 400)
    ref = ref or args.get(key, '')
    ordinal = ref.startswith('#')
    candidates = [dict(id=r[key], slot_ref=r['slot_ref'], title=r['title'][:100]) for r in rows[:3]]
    for field in ('list_id', 'list_revision'):
        if (ordinal or field in args) and meta[field] != args.get(field):
            reject('REVISION_CHANGED', 'Refresh the list and select again.', candidates=candidates)
    matches = [r for r in rows if r['slot_ref' if ordinal else key] == ref]
    if len(matches) != 1:
        reject('AMBIGUOUS_REF' if matches else 'ITEM_NOT_FOUND', 'Choose a current item.', candidates=candidates)
    item = matches[0]
    args[key] = item[key]
    args.update(list_id=meta['list_id'], list_revision=meta['list_revision'])
    return item


def bind(args, key, value):
    if key in args and args[key] != value:
        reject('STALE_EVIDENCE' if 'sha256' in key else 'REVISION_CHANGED',
               'The target changed. Review the latest version before confirming.')
    args[key] = value


def verify_files(registry, provider, artifacts):
    if not artifacts:
        return
    allowed = registry.get_media_allowlist(provider_id=provider)
    for item in artifacts:
        if not str(item.get('media_type', '')).startswith(('image/', 'audio/', 'video/')):
            continue
        entry = allowed.get(item['artifact_id']) or {}
        path = entry.get('raw_path') or entry.get('local_path')
        valid, real, _ = validate_media_filepath(path or '')
        if not valid or not real or not item.get('sha256'):
            reject('STALE_EVIDENCE', 'Media is unavailable or unverified.')
        fd = os.open(real, os.O_RDONLY | os.O_NOFOLLOW)
        try:
            if compute_fd_sha256_and_size(fd)[0] != item['sha256']:
                reject('STALE_EVIDENCE', 'A reviewed file changed. Reopen the evidence.')
        finally:
            os.close(fd)


class CockpitActions:
    def __init__(self, kernel, registry):
        self.kernel = kernel
        self.registry = registry

    def prepare(self, name, arguments, *, call_id=None):
        """Never perform a write here. Keep the canonical operation in the kernel."""
        ok, error = validate_cockpit_tool_args(name, arguments)
        if not ok or resolve_cockpit_action_risk(name, arguments)['risk'] != 'mutate':
            reject('INVALID_COCKPIT_ARGS', error or 'Expected a cockpit action.', 400)
        kernel = self.kernel
        if kernel.guardrails.get_webmcp_tier(name) == 'deny':
            reject('DENIED', 'This operation is disabled by policy.', 403)
        a = copy.deepcopy(arguments)
        a.pop('dry_run', None)
        snap = self.registry.snapshot(provider_id=a.get('provider_id'))
        pid = a['provider_id'] = snap['provider']['id']
        revision = snap['revision']
        if snap['provider'].get('status') in ('empty', 'degraded'):
            reject('SOURCE_UNAVAILABLE', 'Reconnect the selected provider.')
        a.setdefault('idempotency_key', uuid.uuid4().hex)
        target = ''
        if name == 'cockpit.resolve_inbox':
            if not snap['provider'].get('capabilities', {}).get('resolve_inbox'):
                reject('READ_ONLY', 'This inbox is read-only.', 403)
            bind(a, 'if_revision', revision)
            item = resolve_target(a, snap, 'waiting_human', 'decision_id')
            if item['resolved'] or a['choice'] not in item['allowed_choices']:
                reject('CHOICE_UNAVAILABLE', 'The decision or requested choice is no longer available.')
            bind(a, 'item_version', item['decision_version'])
            if item['evidence_sha256']:
                bind(a, 'evidence_sha256', item['evidence_sha256'])
            target = item['title']
        elif name == 'cockpit.reprioritize_item':
            bind(a, 'if_revision', revision)
            if a['action'] in ('bump', 'cancel_queued'):
                if "item_id" in a:
                    a["id"] = a.pop("item_id")
                item = resolve_target(a, snap, "queue", "id")
                a['item_id'] = a.pop('id')
                if item['status'] != 'queued':
                    reject('NOT_QUEUED', 'Only queued work can be changed.')
                bind(a, 'lane', item['lane'])
                target = item['title']
            else:
                a['lane'] = check_lane(a['lane'], snap.get('lanes') or ())
                target = a.get('title') or a['lane']
                if a['action'] == 'add_render' and (not is_card_lane(a['lane']) or
                                                     a['provenance'] != 'live_render'):
                    reject('INVALID_RENDER', 'Select a GPU lane and live render provenance.', 400)
        elif name == 'cockpit.rate_media':
            match = self.registry.get_media_allowlist(provider_id=pid).get(a['artifact_id'])
            if not match or match.get('sha256') != a['evidence_sha256']:
                reject('STALE_EVIDENCE', 'Review the current media version.')
            target = match.get('display_name') or a['artifact_id']
        elif name == 'cockpit.agent_bridge':
            if a['action'] == 'ack':
                self.check_message(snap, a)
            target = a.get('msg_id') or a.get('target')
        elif name == 'cockpit.mount_l0_brick':
            brick = self.registry.export_l0_brick_payload(provider_id=pid)
            if not brick.get('within_budget'):
                reject('OVER_BUDGET', 'The frontier exceeds its token budget.')
            bind(a, 'expected_sha256', brick['sha256'])
            bind(a, 'expected_bus_revision', kernel.bus_revision)
            bind(a, 'destination', 'cockpit/frontier-' + brick['sha256'][:20] + '.md')
            a.setdefault('tier', 'T1')
            target = a['destination']
        else:
            reject('UNKNOWN_OPERATION', 'Unsupported cockpit operation.', 400)

        approval_id = 'apr_' + uuid.uuid4().hex
        operation = dict(name=name, arguments=a, target=target, revision=revision)
        request = dict(id=approval_id, call_id=call_id or 'call_' + uuid.uuid4().hex,
                       args_sha256=canonical_args_sha256(operation), tool_name=name, arguments=a,
                       status='pending', consumed=False, created_at=time.time(),
                       expires_at=time.time() + 120, cockpit=True, target=target, revision=revision)
        with kernel._lock:
            for old in kernel.pending_approvals.values():
                if old.get('cockpit') and old['expires_at'] <= time.time() and old['status'] == 'pending':
                    old.update(status='expired', consumed=True)
            kernel.pending_approvals[approval_id] = request
        preview = dict(approval_id=approval_id, **copy.deepcopy(request))
        kernel.emit('approval_required', preview)
        return dict(**preview, ok=True, needs_confirmation=True, tier='confirm',
                    spoken_summary=sanitize_spoken_summary(
                        f"Confirm {a.get('choice') or a.get('action') or a.get('verdict') or 'mount'} for {target} in Studio."))

    @staticmethod
    def check_message(snap, a):
        latest = next((m for m in reversed(snap['bridge_feed']) if m['msg_id'] == a['msg_id']), None)
        if not latest or any(latest[k] != a[k] for k in ('seq', 'content_digest')):
            reject('REVISION_CHANGED', 'The bridge message changed. Refresh before acknowledging.')

    def finish(self, approval_id):
        with self.kernel._lock:
            req = self.kernel.pending_approvals.get(approval_id, {})
            if not req.get('cockpit') or req.get('status') != 'approved' or not req.get('consumed'):
                reject('NOT_APPROVED', 'No active human approval.', 403)
            req['status'] = 'applying'
        try:
            result = self._apply(req)
            if not result.get('ok'):
                reject('NOT_APPLIED', 'The provider did not confirm the operation.')
        except Exception:
            req['status'] = 'failed'
            raise
        req['status'] = 'recorded'
        return {k: v for k, v in result.items() if k in (
            'ok', 'event_id', 'choice', 'decision_id', 'provider_id', 'action', 'verdict',
            'authorizes_gate', 'delivery_state', 'wakeup_state', 'applied_local', 'next_revision',
            'spoken_summary', 'bus_revision', 'tier', 'status', 'idempotent_replay')}

    def _apply(self, req):
        if time.time() > req['expires_at']:
            reject('EXPIRED', 'Confirmation expired. Review the item again.')
        name, a = req['tool_name'], req['arguments']
        if self.kernel.guardrails.get_webmcp_tier(name) == 'deny':
            reject('DENIED', 'Policy changed.', 403)
        op = dict(name=name, arguments=a, target=req['target'], revision=req['revision'])
        if canonical_args_sha256(op) != req['args_sha256']:
            reject('REVISION_CHANGED', 'The operation changed.')
        pid = a['provider_id']
        reg = self.registry
        snap = reg.snapshot(provider_id=pid)
        if name == 'cockpit.resolve_inbox':
            item = next((i for i in snap['waiting_human'] if i['decision_id'] == a['decision_id']), None)
            if not item or item['title'] != req['target'] or a['choice'] not in item['allowed_choices']:
                reject('REVISION_CHANGED', 'The decision changed.')
            if a['choice'] == 'accept':
                verify_files(reg, pid, item['artifacts'])
            return reg.resolve_inbox(a['decision_id'], **{k: v for k, v in a.items() if k != 'decision_id'})
        if name == 'cockpit.rate_media':
            return reg.rate_media(**a)
        if name == 'cockpit.agent_bridge':
            if a['action'] == 'ack':
                self.check_message(snap, a)
            return reg.bridge_action(a)
        if name == 'cockpit.reprioritize_item':
            return reg.queue_action(a)
        if name == 'cockpit.mount_l0_brick':
            brick = reg.export_l0_brick_payload(provider_id=pid)
            bind(a, 'expected_sha256', brick['sha256'])
            with self.kernel._lock:
                bind(a, 'expected_bus_revision', self.kernel.bus_revision)
                path = a['destination']
                if (self.kernel.workspace_root / path).exists():
                    content = self.kernel.read_file(path, actor='human')['content']
                    if content != brick['markdown']:
                        reject('DESTINATION_CHANGED', 'The destination already has other content.')
                else:
                    self.kernel.write_file(path, brick['markdown'], actor='human',
                                           approval_granted=True, auto_mount_hot=False)
                mounted = self.kernel.mount_file(path, tier=a['tier'], actor='human')
                if mounted.get('ok') is False:
                    reject('MOUNT_FAILED', 'Frontier saved but mount failed.')
                return dict(ok=True, status='mounted', tier=a['tier'], bus_revision=self.kernel.bus_revision)
        reject('UNKNOWN_OPERATION', 'Unsupported action.', 400)


def voice_session(daemon, kernel, owner):
    """Preserve other Chimera tools. Use the real guarded kernel for cockpit calls."""
    session = daemon.create_direct_audio_session()
    previous = getattr(session, '_tool_runner_fn', None)

    async def runner(req):
        if req.tool_name.startswith('cockpit.'):
            response = await asyncio.to_thread(
                kernel.dispatch_tool_call, req.tool_name, dict(req.arguments),
                actor='agent', owner_id=owner, wait_for_approval=False)
            if response.get('ok') and isinstance(response.get('result'), dict):
                return response['result']
            return response
        if previous:
            return await previous(req)
        return build_cockpit_error('UNAVAILABLE', 'No voice tool runner connected.')

    session._tool_runner_fn = runner
    return session
