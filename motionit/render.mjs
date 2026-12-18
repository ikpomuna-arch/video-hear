import { createRenderJob, executeRenderJob } from "@hyperframes/producer";
import path from "node:path";
import fs from "node:fs";

const [projectArg, outputArg] = process.argv.slice(2);
if (!projectArg || !outputArg) {
  process.stderr.write("Usage: node render.mjs <project-directory> <output.mp4>\n");
  process.exit(2);
}
const projectDir = path.resolve(projectArg);
const outputPath = path.resolve(outputArg);
if (!fs.existsSync(path.join(projectDir, "index.html"))) {
  throw new Error("Motionit project is missing index.html");
}
fs.mkdirSync(path.dirname(outputPath), { recursive: true });

const job = createRenderJob({
  fps: 30,
  quality: "standard",
  format: "mp4"
});
await executeRenderJob(job, projectDir, outputPath, (currentJob, message) => {
  process.stdout.write(JSON.stringify({
    progress: Number(currentJob.progress || 0),
    message: String(message || "Rendering HTML and GSAP frames.")
  }) + "\n");
});
process.stdout.write(JSON.stringify({ done: true, output: outputPath }) + "\n");
