(() => {
  "use strict";

  const videos = [...document.querySelectorAll("video.origin-logo-media")];
  if (!videos.length) return;

  const motion = matchMedia("(prefers-reduced-motion: reduce)");
  const visibility = new Map(videos.map((video) => [video, true]));

  function update(video) {
    if (motion.matches || !visibility.get(video)) {
      video.pause();
      if (motion.matches) video.currentTime = 0;
      return;
    }
    video.play().catch(() => {
      // The muted poster remains visible if a browser blocks autoplay.
    });
  }

  const observer = new IntersectionObserver((entries) => {
    for (const entry of entries) {
      visibility.set(entry.target, entry.isIntersecting);
      update(entry.target);
    }
  }, { rootMargin: "120px" });

  for (const video of videos) {
    observer.observe(video);
    update(video);
  }

  const updateAll = () => videos.forEach(update);
  if (motion.addEventListener) motion.addEventListener("change", updateAll);
  else motion.addListener(updateAll);
})();
