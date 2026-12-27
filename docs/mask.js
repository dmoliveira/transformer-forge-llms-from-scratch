const tokens = ["the", "cat", "sat", "down"];
const grid = document.querySelector(".matrix");
const buttons = document.querySelectorAll(".controls button");

function select(index) {
  buttons.forEach((button, i) => button.setAttribute("aria-pressed", i === index));
  grid.replaceChildren();
  function cell(text, style = "") {
    const span = document.createElement("span");
    span.textContent = text;
    span.className = style;
    grid.append(span);
  }
  cell("Keys →");
  tokens.forEach(token => cell(token));
  tokens.forEach((query, row) => {
    cell(query);
    tokens.forEach((key, column) => {
      const visible = column <= row;
      cell(visible ? "✓" : "×", (visible ? "visible" : "masked") + (row === index ? " active" : ""));
    });
  });
  document.querySelector("output").textContent =
    "Visible · " + tokens.slice(0, index + 1).join(" ") + " · Target · " + (tokens[index + 1] ?? "unknown");
}
buttons.forEach((button, i) => button.addEventListener("click", () => select(i)));
select(1);
