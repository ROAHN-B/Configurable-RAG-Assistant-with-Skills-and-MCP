import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import ReactMarkdown from "react-markdown";
import rehypeKatex from "rehype-katex";
import remarkMath from "remark-math";
import "katex/contrib/mhchem";
import { describe, expect, it } from "vitest";
import { normalizeMath } from "./math";

const render = (markdown: string) =>
  renderToStaticMarkup(
    createElement(
      ReactMarkdown,
      { remarkPlugins: [remarkMath], rehypePlugins: [[rehypeKatex, { throwOnError: false, strict: "ignore" }]] },
      normalizeMath(markdown),
    ),
  );

describe("normalizeMath", () => {
  it("converts \\( \\) and \\[ \\] to dollars", () => {
    expect(normalizeMath("a \\(x_1\\) b")).toBe("a $x_1$ b");
    expect(normalizeMath("\\[Mg + O_2\\]")).toBe("$$Mg + O_2$$");
  });
  it("leaves ordinary text and dollars alone", () => {
    expect(normalizeMath("Fe + H2O [a.pdf, p. 3]")).toBe("Fe + H2O [a.pdf, p. 3]");
    expect(normalizeMath("$x$")).toBe("$x$");
  });
});

describe("equations are typeset", () => {
  it("renders the iron and steam equation", () => {
    const html = render("$3\\text{Fe}(s) + 4\\text{H}_2\\text{O}(g) \\rightarrow \\text{Fe}_3\\text{O}_4(s) + 4\\text{H}_2(g)$");
    expect(html).toContain('class="katex"');
    expect(html).toContain('<span class="mrel">→</span>'); // a real arrow, not the text \rightarrow
    expect(html).toContain("<msub>"); // subscripts such as H2 and Fe3O4
  });
  it("renders chemistry written with \\ce", () => {
    expect(render("$\\ce{2H2 + O2 -> 2H2O}$")).toContain('class="katex"');
  });
  it("renders the parenthesis delimiters too", () => {
    expect(render("so \\(\\text{CaCO}_3\\) forms")).toContain('class="katex"');
  });
  it("shows invalid LaTeX as text instead of crashing", () => {
    expect(() => render("$\\notacommand{$")).not.toThrow();
  });
});