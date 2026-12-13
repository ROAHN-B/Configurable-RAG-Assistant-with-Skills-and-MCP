// Helpers for the skill picker. The picker value is "" (no skill), "auto", or a skill's name.
import type { SkillInfo, SkillUse } from "./types";

export const NO_SKILL = "";
export const AUTO = "auto";

/** The value to start with: the remembered one if it still exists, otherwise no skill. */
export function initialSkill(saved: string | null, skills: SkillInfo[]): string {
  if (saved === AUTO) return AUTO;
  if (saved && skills.some((s) => s.name === saved)) return saved;
  return NO_SKILL;
}

/** One line telling the reader which skill was used and how it was chosen. */
export function describeSkill(use: SkillUse | null | undefined, autoRequested: boolean): string | null {
  if (use) {
    if (!use.auto) return `Skill: ${use.name}`;
    return use.score === null ? `Skill: ${use.name} (auto)` : `Skill: ${use.name} (auto, ${Math.round(use.score * 100)}% match)`;
  }
  return autoRequested ? "Auto: no skill matched, answered in the default way" : null;
}

/** A hint under the picker about what the current choice does. */
export function pickerHint(value: string, skills: SkillInfo[]): string | null {
  if (value === AUTO) return "Picks the best skill for each question, or none if nothing fits.";
  const skill = skills.find((s) => s.name === value);
  return skill ? skill.description : null;
}