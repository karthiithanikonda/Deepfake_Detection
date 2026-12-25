import React from "react";
import { Panel } from "./ui";

export function About() {
  return (
    <>
      <h1>About this project</h1>
      <Panel title="How it works">
        <p>Frames are taken from the video and YuNet finds the face in each one. Two models score the faces, and a third one takes over when the video is strongly compressed. The start
          of the sound is removed, the rest is turned into spectrograms, and two models score them. Each side becomes a
          probability, and the two are combined with the rule "fake if the face or the voice is fake".</p>
        <p>If there is no face or no usable sound, that part is left out and the result says so.</p>
      </Panel>
      <Panel title="Models">
        <ul>
          <li>Video: VideoDeepfakeNet and MobileNetV3-Small, trained in this project. For strongly compressed videos: the FakeAVCeleb Xception, trained further in this project.</li>
          <li>Audio: AudioNet, trained in this project without the silent start that gives FakeAVCeleb fakes away, and the original FakeAVCeleb Xception.</li>
          <li>Face detection: YuNet from OpenCV.</li>
        </ul>
      </Panel>
      <Panel title="What it cannot do">
        <ul>
          <li>All models were trained and tested on the FakeAVCeleb dataset only. Other kinds of deepfakes are not proven to be detected.</li>
          <li>Strong compression hides the traces of a fake face. For videos from messaging apps or social networks, a "real" result is weak evidence.</li>
          <li>It does not check whether lips and sound match.</li>
          <li>It makes mistakes in both directions. The measured error rates are in MODEL_EVALUATION_REPORT.md.</li>
          <li>A result is an AI-generated assessment, not definitive proof of manipulation.</li>
        </ul>
      </Panel>
    </>
  );
}
