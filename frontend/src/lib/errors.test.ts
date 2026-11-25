import { describe, expect, it } from "vitest";
import { fieldErrorsFrom422 } from "./errors";

describe("fieldErrorsFrom422", () => {
  it("maps title and description", () => {
    const result = fieldErrorsFrom422([
      { loc: ["body", "title"], msg: "too short", type: "x" },
      { loc: ["body", "description"], msg: "too long", type: "x" },
    ]);
    expect(result).toEqual({ title: "too short", description: "too long", other: [] });
  });

  it("puts unknown fields into other", () => {
    const result = fieldErrorsFrom422([{ loc: ["body", "issue_type"], msg: "Input should be 'Bug'", type: "x" }]);
    expect(result.other).toEqual(["issue_type: Input should be 'Bug'"]);
  });

  it("uses request when the loc tail is empty", () => {
    expect(fieldErrorsFrom422([{ loc: ["body"], msg: "bad", type: "x" }]).other).toEqual(["request: bad"]);
  });

  it("falls back for non-array detail", () => {
    expect(fieldErrorsFrom422("oops").other).toEqual(["The server rejected the input."]);
  });

  it("keeps the first title error", () => {
    const result = fieldErrorsFrom422([
      { loc: ["body", "title"], msg: "first", type: "x" },
      { loc: ["body", "title"], msg: "second", type: "x" },
    ]);
    expect(result.title).toBe("first");
  });
});
