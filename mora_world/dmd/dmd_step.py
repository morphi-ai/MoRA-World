"""Shared DMD score algebra; generator/backward paths are injected explicitly."""

import torch

from mora_world.dmd.config import student_due
from mora_world.dmd.exit_schedule import for_update
from mora_world.dmd.objectives import dmd_gradient, score, score_inputs, surrogate


def run_dmd_step(
    *, generate, student, teacher, aux, ema, rng, config, state, stats, step, accum, next_inputs, update, log
):
    if student_due(step, config):
        student_config = for_update(config, state, "student", rng.device)
        losses = []
        for micro in range(accum):
            inputs, provenance = next_inputs("student")
            inputs.pop("input_latents", None)
            stats.setdefault("student_samples", []).append(
                dict(
                    route=provenance["route"],
                    index=provenance["index"],
                    source=provenance.get("source"),
                    draw=provenance.get("role_draw"),
                )
            )
            stats["student_route"] = provenance["route"]
            stats["student_index"] = provenance["index"]
            generated, exit_index = generate(student, inputs, rng, student_config, True, stats)
            with torch.no_grad():
                s = score_inputs(generated.detach(), inputs, rng, config)
                sigma = s.noise_sigma if s.noise_sigma is not None else 1.0 - s.time
                real = s.noisy + sigma * score(teacher, inputs, s)
                fake = s.noisy + sigma * score(aux, inputs, s)
                gradient = dmd_gradient(fake, real, generated.detach())
            loss = surrogate(generated, gradient)
            losses.append(float(loss.detach()))
            log("student_backward_start", step=step + 1, micro=micro + 1)
            norm = update(student, loss, boundary=micro == accum - 1)
            stats["student_exit"] = exit_index
            log(
                "student_micro",
                step=step + 1,
                micro=micro + 1,
                loss=losses[-1],
                score_video_t=float(s.time),
                score_audio_t=float(s.audio_time),
                score_audio_policy=config["score_audio_policy"],
            )
            del inputs, generated, s, real, fake, gradient, loss
        state["student_updates"] += 1
        ema.update(student_updates=state["student_updates"], outer_step=step + 1)
        stats.update(student_updated=True, loss_student=sum(losses) / accum, student_grad_norm=norm)
    critic_config = for_update(config, state, "critic", rng.device)
    losses = []
    for micro in range(accum):
        # Independent data/rollout for the critic, after the student update.
        inputs, provenance = next_inputs("critic")
        inputs.pop("input_latents", None)
        stats.setdefault("critic_samples", []).append(
            dict(
                route=provenance["route"],
                index=provenance["index"],
                source=provenance.get("source"),
                draw=provenance.get("role_draw"),
            )
        )
        stats["critic_route"] = provenance["route"]
        with torch.no_grad():
            generated, exit_index = generate(student, inputs, rng, critic_config, False, stats)
        s = score_inputs(generated.detach(), inputs, rng, config)
        prediction = score(aux, inputs, s, grad=True)
        loss = (prediction - (generated.detach() - s.noise)).square().mean()
        losses.append(float(loss.detach()))
        norm = update(aux, loss, boundary=micro == accum - 1)
        stats["critic_exit"] = exit_index
        log(
            "critic_micro",
            step=step + 1,
            micro=micro + 1,
            loss=losses[-1],
            score_video_t=float(s.time),
            score_audio_t=float(s.audio_time),
            score_audio_policy=config["score_audio_policy"],
        )
        del inputs, generated, s, prediction, loss
    state["critic_updates"] += 1
    if config["stage"] == "cfpp_dmd":
        ema.on_outer_step_end(student_updates=state["student_updates"], outer_step=step + 1)
    stats.update(loss_critic=sum(losses) / accum, critic_grad_norm=norm)
    return provenance
