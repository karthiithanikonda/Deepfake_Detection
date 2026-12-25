// Browser check of the whole app. The backend must be running, with frontend/dist built.
//   npm install --no-save playwright && npx playwright install chromium
//   node e2e/run.mjs path/to/video.mp4 path/to/voice.wav
import assert from "node:assert/strict";
import { chromium } from "playwright";

const [video, audio] = process.argv.slice(2);
assert(video && audio, "Give a video with a face and an audio file.");
const base = process.env.APP_URL || "http://127.0.0.1:8001/";
const browser = await chromium.launch();
const page = await browser.newPage();
const problems = [];
page.on("pageerror", (error) => problems.push(String(error)));
const input = (index = 0) => page.locator("input[type=file]").nth(index);
const start = async () => {
  await page.click("text=Start analysis");
  await page.waitForSelector(".verdict", { timeout: 120_000 });
};

try {
  const name = `check${Date.now()}`;
  await page.goto(`${base}#/history`);
  await page.waitForSelector("text=Username or email"); // signed-out visitors are sent to sign in
  await page.goto(`${base}#/register`);
  await page.fill("input[autocomplete=username]", name);
  await page.fill("input[type=email]", `${name}@example.com`);
  await page.fill("input[type=password]", "check password");
  await page.click("button:has-text('Create account')");
  await page.waitForSelector(`text=Hello, ${name}`);

  await page.goto(`${base}#/upload/video`);
  await input().setInputFiles({ name: "notes.txt", mimeType: "text/plain", buffer: Buffer.from("x") });
  assert.match(await page.innerText(".notice.error"), /not supported/);
  await input().setInputFiles(video);
  await start();
  assert.match(await page.innerText(".verdict"), /REAL|FAKE/);
  const [download] = await Promise.all([page.waitForEvent("download"), page.click("text=Download PDF report")]);
  assert.match(download.suggestedFilename(), /\.pdf$/);
  await page.click("text=View report");
  await page.waitForSelector("h1:has-text('Forensic report')");

  await page.goto(`${base}#/upload/audio`);
  await input().setInputFiles(audio);
  await start();
  assert.match(await page.innerText("main"), /No video was uploaded/);

  await page.goto(`${base}#/upload/combined`);
  await input(0).setInputFiles(video);
  await input(1).setInputFiles(audio);
  await start();
  await page.setViewportSize({ width: 390, height: 800 });
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), 390, "page is wider than a phone");

  await page.goto(`${base}#/history`);
  await page.waitForSelector("tbody tr");
  assert.equal(await page.locator("tbody tr").count(), 3);
  await page.locator("tbody button").first().click();
  await page.click(".confirm .danger");
  await page.waitForFunction(() => document.querySelectorAll("tbody tr").length === 2);
  await page.click("text=Sign out");
  await page.waitForSelector("text=Username or email");
  assert.deepEqual(problems, []);
  console.log("Browser check passed");
} finally {
  await browser.close();
}
