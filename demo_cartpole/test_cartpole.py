"""Physics, causal noisy sensing, delay sequencing, and display regression checks."""

import unittest
from tempfile import TemporaryDirectory
from unittest.mock import patch
import numpy as np

from dashboard import PlotDashboard
from env_wrapper import CartPoleEnv
from run_demo import pd_action
from sensors import AngleSensor
from recorder import ExactFrameRecordVideo, ImageSequenceClip


class CartPoleTests(unittest.TestCase):
    def test_initial_state_and_cart_mounted_guides(self):
        env=CartPoleEnv()
        try:
            obs,info=env.reset(seed=7)
            np.testing.assert_allclose(obs,[0,np.deg2rad(10),0,0],atol=1e-12)
            np.testing.assert_allclose(env.model.joint('slider').range,[-10,10])
            for name in ['limit_minus','limit_plus','upright_0','upright_9']:
                before=env.data.site(name).xpos.copy();rotation=env.data.site(name).xmat.copy()
                camera_before=env.data.camera('overview').xpos.copy()
                marker_before=env.data.geom('rail_marker_0').xpos.copy()
                qpos=env.data.qpos.copy()+[.3,.1]
                env.unwrapped.set_state(qpos,np.zeros(2))
                np.testing.assert_allclose(env.data.site(name).xpos-before,[.3,0,0],atol=1e-10)
                np.testing.assert_allclose(env.data.site(name).xmat,rotation,atol=1e-10)
                np.testing.assert_allclose(env.data.camera('overview').xpos,camera_before,atol=1e-10)
                np.testing.assert_allclose(env.data.geom('rail_marker_0').xpos,marker_before,atol=1e-10)
        finally:env.close()

    def test_noise_precedes_delay_increase_and_seed_is_reproducible(self):
        env=CartPoleEnv(initial_angle_deg=0,max_episode_steps=200)
        try:
            for time,delay in [(0,.01),(3,.01),(5.998,.01),(6,.05),(11.998,.05),(12,.1),(60,.1)]:
                self.assertEqual(env.delay_at(time),delay)
            def trace(seed):
                env.reset(seed=seed);values=[];angles=[]
                for _ in range(160):
                    obs,_,term,_,info=env.step([0])
                    self.assertFalse(term)
                    if info['elapsed_time']<3:self.assertEqual(info['angle_noise_deg'],0)
                    else:
                        self.assertLessEqual(abs(info['angle_noise_deg']),2)
                        values.append(info['angle_noise_deg'])
                    angles.append(obs[1])
                    if len(angles)>=5:
                        expected=np.dot([26,-27,-40,-13,54],angles[-5:])/(70*env.dt)
                        self.assertAlmostEqual(obs[3],expected,places=9)
                return values
            values=trace(7);self.assertEqual(values,trace(7));self.assertNotEqual(values,trace(8))
            self.assertGreater(max(values),1.5);self.assertLess(min(values),-1.5)
        finally:env.close()

    def test_quadratic_exact_velocity_and_no_future_dependence(self):
        sensor=AngleSensor(.05,noise_deg=0)
        rng=np.random.default_rng(7)
        sensor.sample(0,0,rng)
        for t in [.05,.1,.15,.2,.218]:
            angle=.2*t+.3*t*t
            _,speed=sensor.sample(angle,t,rng)
            if t>=.1:self.assertAlmostEqual(speed,.2+.6*t,places=10)
        def estimate(values):
            sensor.clear();result=[]
            for i,value in enumerate(values):result.append(sensor.sample(value,i*.05,rng)[1])
            return result
        prefix=[0,.1,.2,-.1,.3,-.2]
        np.testing.assert_array_equal(estimate(prefix+[10,20])[:len(prefix)],estimate(prefix+[-10,-20])[:len(prefix)])
        sensor.clear();self.assertEqual(len(sensor.angles),0)
        self.assertEqual(sensor.sample(.5,0,rng)[1],0)

    def test_delay_queue_reset_and_force_saturation(self):
        env=CartPoleEnv(initial_angle_deg=0,noise_deg=0,delay_schedule=((0,.09),))
        try:
            env.reset(seed=7)
            for command,expected in [(1000,0),(-1000,100),(5,-100)]:
                _,_,_,_,info=env.step([command])
                self.assertAlmostEqual(info['applied_force'],expected)
                self.assertLessEqual(info['peak_force'],100)
                self.assertLessEqual(abs(info['commanded_force']),100)
            env.reset(seed=7);_,_,_,_,info=env.step([0])
            self.assertEqual(info['applied_force'],0);self.assertEqual(len(env.command_history),1)
        finally:env.close()

    def test_default_scenario_traces_loss_to_eighty_degrees(self):
        env=CartPoleEnv()
        try:
            obs,_=env.reset(seed=7);continued=False
            for _ in range(env.max_episode_steps):
                obs,reward,term,trunc,info=env.step(pd_action(obs,env.action_space))
                self.assertLessEqual(info['peak_force'],100)
                self.assertFalse(info['rail_limit_ever_active'])
                self.assertGreater(info['minimum_rail_margin'],7)
                if term or trunc:break
                if info['control_lost']:continued=True
                self.assertEqual(reward,0)
                self.assertLessEqual(abs(info['angle_deg']),80)
            self.assertTrue(term);self.assertTrue(continued)
            self.assertGreater(info['control_loss_time'],6)
            self.assertGreater(info['elapsed_time'],info['control_loss_time'])
            self.assertGreater(abs(info['angle_deg']),80);self.assertLess(abs(info['angle_deg']),81)
            self.assertAlmostEqual(reward,info['control_loss_time']-.002)
            with self.assertRaises(RuntimeError):env.step([0])
        finally:env.close()

    def test_higher_force_cap_avoids_default_failure_without_changing_feedback(self):
        env=CartPoleEnv(force_limit=150)
        try:
            obs,_=env.reset(seed=7)
            np.testing.assert_allclose(env.model.actuator_ctrlrange[0],[-150,150])
            np.testing.assert_allclose(env.model.actuator_forcerange[0],[-150,150])
            peak_angle=0.
            for _ in range(env.max_episode_steps):
                obs,reward,term,trunc,info=env.step(pd_action(obs,env.action_space))
                self.assertFalse(term);self.assertFalse(info['control_lost'])
                self.assertFalse(info['rail_limit_ever_active'])
                self.assertLessEqual(info['peak_force'],150)
                peak_angle=max(peak_angle,abs(info['angle_deg']))
                if trunc:break
            self.assertTrue(trunc)
            self.assertEqual(info['elapsed_time'],60)
            self.assertLess(peak_angle,15)
            self.assertGreater(info['minimum_rail_margin'],8)
        finally:env.close()

    def test_noise_alone_does_not_trigger_stop(self):
        env=CartPoleEnv(initial_angle_deg=0,noise_deg=1000,noise_start=0)
        try:
            obs,_=env.reset(seed=7)
            self.assertGreater(abs(np.rad2deg(obs[1])),80)
            _,_,term,_,info=env.step([0]);self.assertFalse(term);self.assertEqual(info['angle_deg'],0)
        finally:env.close()

    def test_clean_control_at_two_sample_intervals(self):
        for dt in [.05,.1]:
            env=CartPoleEnv(noise_deg=0,delay_schedule=((0,0),),control_dt=dt,max_episode_steps=round(20/dt))
            try:
                obs,_=env.reset(seed=7)
                for _ in range(env.max_episode_steps):
                    obs,_,term,trunc,info=env.step(pd_action(obs,env.action_space))
                    self.assertFalse(term);self.assertFalse(info['control_lost'])
                self.assertTrue(trunc)
                if dt==.05:
                    self.assertLess(abs(info['angle_deg']),.1)
                    self.assertLess(abs(info['cart_position']),.02)
            finally:env.close()

    def test_dense_reward_and_truncation(self):
        env=CartPoleEnv(max_episode_steps=1,terminal_reward_only=False)
        try:
            obs,_=env.reset(seed=7)
            _,r,term,trunc,info=env.step(pd_action(obs,env.action_space))
            self.assertEqual(r,1);self.assertFalse(term);self.assertTrue(trunc);self.assertEqual(info['terminal_reward'],0)
        finally:env.close()

    def test_dashboard_shape_force_and_reset(self):
        env=PlotDashboard(CartPoleEnv(),duration=20)
        try:
            env.reset(seed=7)
            _,_,_,_,info=env.step([1000])
            self.assertEqual(env.samples[-1][4],info['applied_force'])
            frame = env.render()
            self.assertEqual(frame.shape,(1376,880,3))
            # The left marker uses the true state, not the controller's estimate.
            y, x = np.where(np.all(frame[:285, :276] == (255, 195, 75), axis=2))
            rate = np.rad2deg(info['angular_velocity'])
            bound = max(30, 10 * np.ceil(abs(rate) / 10))
            self.assertAlmostEqual(x.mean(), 163 + 94 * info['angle_deg'] / 16, delta=1)
            self.assertAlmostEqual(y.mean(), 180 - 94 * rate / bound, delta=1)
            # Input angle is positive and force saturated on the right plot.
            self.assertTrue(np.any(np.all(frame[80:92, 439:552] == (255, 195, 75), axis=2)))
            env.reset(seed=7);self.assertEqual(len(env.samples),1)
        finally:env.close()

    def test_recording_preserves_each_frame(self):
        frames=[np.full((2,2,3),i%256,dtype=np.uint8) for i in range(262)];captured=[]
        def capture(clip,*args,**kwargs):captured.extend(clip.iter_frames())
        with TemporaryDirectory() as folder:
            env=ExactFrameRecordVideo(CartPoleEnv(),folder,gc_trigger=None)
            try:
                env.start_recording('index-test');env.recorded_frames=frames
                with patch.object(ImageSequenceClip,'write_videofile',capture):env.stop_recording()
                np.testing.assert_array_equal(captured,frames)
            finally:env.close()

    def test_invalid_settings(self):
        for kwargs in [{'frame_skip':0},{'frame_skip':True},{'control_dt':.051},{'max_episode_steps':0},
                       {'initial_angle_deg':80},{'noise_deg':-1},{'noise_start':-1},{'angle_window':2},
                       {'velocity_estimator':'centered'},{'delay_schedule':((3,.05),)},
                       {'force_limit':0},{'force_limit':float('nan')}]:
            with self.subTest(kwargs=kwargs),self.assertRaises(ValueError):CartPoleEnv(**kwargs)


if __name__=='__main__':unittest.main()
