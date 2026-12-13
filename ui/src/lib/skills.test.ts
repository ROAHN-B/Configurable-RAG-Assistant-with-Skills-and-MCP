import { describe, expect, it } from "vitest";
import { describeSkill, initialSkill, pickerHint } from "./skills";
import type { SkillInfo } from "./types";

const skill = (name: string, description = "d"): SkillInfo => ({ name, description, collection: null, top_k: null, output_format: null });
const skills = [skill("brief", "Short answers."), skill("deep")];

describe("initialSkill", () => {
  it("keeps a remembered skill that still exists, and auto", () => {
    expect(initialSkill("brief", skills)).toBe("brief");
    expect(initialSkill("auto", skills)).toBe("auto");
  });
  it("falls back to no skill when the remembered one is gone or nothing was saved", () => {
    expect(initialSkill("deleted", skills)).toBe("");
    expect(initialSkill(null, skills)).toBe("");
  });
});

describe("describeSkill", () => {
  it("says how the skill was chosen", () => {
    expect(describeSkill({ name: "brief", auto: false, score: null }, false)).toBe("Skill: brief");
    expect(describeSkill({ name: "brief", auto: true, score: 0.626 }, true)).toBe("Skill: brief (auto, 63% match)");
    expect(describeSkill({ name: "brief", auto: true, score: null }, true)).toBe("Skill: brief (auto)");
  });
  it("explains an auto request that matched nothing, and says nothing when no skill was asked for", () => {
    expect(describeSkill(null, true)).toContain("no skill matched");
    expect(describeSkill(null, false)).toBeNull();
    expect(describeSkill(undefined, false)).toBeNull();
  });
});

describe("pickerHint", () => {
  it("describes the current choice", () => {
    expect(pickerHint("brief", skills)).toBe("Short answers.");
    expect(pickerHint("auto", skills)).toContain("best skill");
    expect(pickerHint("", skills)).toBeNull();
  });
});